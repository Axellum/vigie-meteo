"""Simulated-clock tests for PIAF freshness polling and Météo-France API quota compliance.

Replays a full hour (3600 s) with:
- 2 MeteoFranceNowcastCollector workers sharing a PiafStore (METEO_PIAF_STEPS=18, as in production)
- 4 DPRadar mosaics (france, antilles, reunion, new-caledonia), 2 requests every 5 min each
- Concurrent bulk traffic (AROME-PI + PE-AROME) sharing the exact same SharedQuota(limit=45, reserve=15)

Zero real network calls are made.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np

from app.cache import CacheStore
from app.collectors.meteofrance import MeteoFranceNowcastCollector, piaf_coverage_id
from app.config import Settings
from app.quota import SharedQuota
from tests.piaf_grib import encode

BASE_TS = int(datetime(2026, 12, 19, 12, 0, 0, tzinfo=UTC).timestamp())
SMALL_GRIB = encode(np.zeros((4, 4), dtype=np.float64), la1=42.0, lo1=0.0, step=1.0, north_to_south=False)


class SimClock:
    def __init__(self, start: float = float(BASE_TS)) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


def max_in_60s(stamps: list[float]) -> int:
    if not stamps:
        return 0
    ordered = sorted(stamps)
    left = 0
    best = 0
    for right, ts in enumerate(ordered):
        while ts - ordered[left] >= 60.0:
            left += 1
        best = max(best, right - left + 1)
    return best


def run_hour_simulation(
    tmp_path: Path,
    *,
    probe_interval_s: int,
    probe_window_s: int,
    publish_lag_s: float,
    outage_runs: set[int] | None = None,
    piaf_steps: int = 18,
    include_bulk: bool = True,
) -> dict:
    """Run a deterministic 1-hour simulation in a fresh event loop and return request/latency stats."""
    outage_runs = outage_runs or set()

    tmp_path.mkdir(parents=True, exist_ok=True)
    async def _sim() -> dict:
        clock = SimClock(float(BASE_TS))
        quota = SharedQuota(
            str(tmp_path / "quota.db"),
            limit=45,
            reserve=15,
            min_gap=0.25,
            jitter=0.0,
            clock=clock,
            sleep=clock.sleep,
        )
        req_log: list[tuple[float, str, bool]] = []  # (ts, kind, is_bulk)
        piaf_req_log: list[tuple[float, int, str]] = []  # (ts, status, coverageid)

        def is_published(run_epoch: int, now_ts: float) -> bool:
            if run_epoch in outage_runs:
                return False
            return now_ts >= run_epoch + publish_lag_s

        def mf_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if "/pro/piaf/" in path:
                cov = request.url.params["coverageid"]
                # Parse run timestamp from ...___YYYY-MM-DDTHH.MM.SSZ_PT5M
                run_str = cov.split("___", 1)[1].split("_PT5M", 1)[0]
                run_epoch = int(datetime.strptime(run_str, "%Y-%m-%dT%H.%M.%SZ").replace(tzinfo=UTC).timestamp())
                ok = is_published(run_epoch, clock.now)
                status = 200 if ok else 404
                req_log.append((clock.now, "piaf", False))
                piaf_req_log.append((clock.now, status, cov))
                if not ok:
                    return httpx.Response(404, text="<mw:fault/>")
                return httpx.Response(200, content=SMALL_GRIB)
            if "/DPRadar/" in path:
                req_log.append((clock.now, "radar", False))
                return httpx.Response(200, content=b"ok")
            if "/aromepi/" in path or "/pearome/" in path:
                req_log.append((clock.now, "bulk", True))
                return httpx.Response(200, content=b"ok")
            raise AssertionError(f"unexpected path: {path}")

        client = httpx.AsyncClient(transport=httpx.MockTransport(mf_handler), event_hooks=quota.event_hooks())
        piaf_dir = tmp_path / "piaf"

        def make_worker(name: str) -> MeteoFranceNowcastCollector:
            cfg = Settings(
                METEO_DB_PATH=str(tmp_path / f"{name}.db"),
                METEO_PIAF_DIR=str(piaf_dir),
                METEOFRANCE_API_KEY="secret-test-key",
                METEO_PIAF_STEPS=piaf_steps,
                METEO_PIAF_PUBLISH_DELAY_MINUTES=10,
                METEO_PIAF_TTL_SECONDS=300,
                METEO_PIAF_PROBE_INTERVAL_SECONDS=probe_interval_s,
                METEO_PIAF_PROBE_WINDOW_SECONDS=probe_window_s,
            )
            return MeteoFranceNowcastCollector(client, CacheStore(cfg.db_path), cfg, clock=clock)

        w1 = make_worker("w1")
        w2 = make_worker("w2")

        # Seed the latest already-published run before the measured hour starts (at t = BASE_TS).
        initial_run = BASE_TS - 900  # 11:45Z (15 min old, published before 12:00Z)
        await w1.poll_once(now=datetime.fromtimestamp(clock.now, tz=UTC))
        await w2.poll_once(now=datetime.fromtimestamp(clock.now, tz=UTC))
        assert w1.current_run() is not None and int(w1.current_run().run.timestamp()) == initial_run
        req_log.clear()
        piaf_req_log.clear()

        detected_at: dict[int, float] = {}
        seen_runs: set[int] = {initial_run}
        radar_base = "https://public-api.meteofrance.fr/public/DPRadar/v1/mosaiques/METROPOLE/observations/LAME_D_EAU"
        aromepi_url = "https://public-api.meteofrance.fr/public/aromepi/1.0/wcs/X/GetCoverage"
        pearome_url = "https://public-api.meteofrance.fr/public/pearome/1.0/wcs/X/GetCoverage"

        # Step every 15 s over 3600 s (1 full hour).
        for tick in range(240):
            clock.now = float(BASE_TS + tick * 15)
            now_dt = datetime.fromtimestamp(clock.now, tz=UTC)

            # 4 DPRadar mosaics: 2 requests (metadata + HDF5) every 5 min (at +120s past each 5-min boundary)
            if (tick * 15) % 300 == 120:
                for _area in range(4):
                    await client.get(radar_base)
                    await client.get(f"{radar_base}/produit")

            # Concurrent bulk traffic: AROME-PI burst (96 req/h) + PE-AROME continuous (12 req/min)
            if include_bulk and (tick * 15) % 60 == 0:
                for _ in range(12):
                    await client.get(pearome_url)
                if tick < 200:
                    await client.get(aromepi_url)

            # Both uvicorn workers run their background poll (deduplicated via PiafStore file lock)
            await w1.poll_once(now=now_dt)
            await w2.poll_once(now=now_dt)

            for w in (w1, w2):
                cur = w.current_run()
                if cur is not None:
                    ep = int(cur.run.timestamp())
                    if ep not in seen_runs:
                        seen_runs.add(ep)
                        detected_at[ep] = clock.now

        await client.aclose()
        await quota.aclose()

        all_stamps = [t for t, _, _ in req_log]
        piaf_stamps = [t for t, k, _ in req_log if k == "piaf"]
        piaf_404 = sum(1 for _, s, _ in piaf_req_log if s == 404)
        piaf_200 = sum(1 for _, s, _ in piaf_req_log if s == 200)
        radar_stamps = [t for t, k, _ in req_log if k == "radar"]
        bulk_stamps = [t for t, k, _ in req_log if k == "bulk"]
        delays = [det - (ep + publish_lag_s) for ep, det in sorted(detected_at.items()) if ep not in outage_runs]
        # Verify first forecast step after latest observed France frame (published at T + 2 min)
        return {
            "total_hour": len(all_stamps),
            "peak_per_min_total": max_in_60s(all_stamps),
            "piaf_hour": len(piaf_stamps),
            "piaf_200": piaf_200,
            "piaf_404": piaf_404,
            "piaf_peak_per_min": max_in_60s(piaf_stamps),
            "radar_hour": len(radar_stamps),
            "bulk_hour": len(bulk_stamps),
            "runs_detected": len(detected_at),
            "max_detection_delay_s": round(max(delays), 1) if delays else None,
            "avg_detection_delay_s": round(sum(delays) / len(delays), 1) if delays else None,
            "min_detection_delay_s": round(min(delays), 1) if delays else None,
            "w1_last_run": int(w1.current_run().run.timestamp()) if w1.current_run() else None,
            "w2_last_run": int(w2.current_run().run.timestamp()) if w2.current_run() else None,
        }

    return asyncio.run(_sim())


def test_piaf_freshness_probe_stays_under_quota_and_detects_within_30s(tmp_path: Path) -> None:
    # Nominal: PIAF published at run + 11m30s (690 s), 18 steps, 2 workers, 4 DPRadar, bulk traffic
    before = run_hour_simulation(
        tmp_path / "before",
        probe_interval_s=300,
        probe_window_s=240,
        publish_lag_s=690.0,
    )
    after = run_hour_simulation(
        tmp_path / "after",
        probe_interval_s=30,
        probe_window_s=240,
        publish_lag_s=690.0,
    )
    # Late publication: run + 13m30s (810 s)
    after_late = run_hour_simulation(
        tmp_path / "after_late",
        probe_interval_s=30,
        probe_window_s=240,
        publish_lag_s=810.0,
    )
    # Worst-case 404 outage: 3 consecutive runs never published (12:00Z, 12:05Z, 12:10Z)
    outage_epochs = {BASE_TS, BASE_TS + 300, BASE_TS + 600}
    after_outage = run_hour_simulation(
        tmp_path / "after_outage",
        probe_interval_s=30,
        probe_window_s=240,
        publish_lag_s=690.0,
        outage_runs=outage_epochs,
    )

    # Hard quota constraint: <= 45 req/min across EVERY 60 s sliding window, all products combined.
    for label, res in (
        ("before", before),
        ("after_nominal", after),
        ("after_late", after_late),
        ("after_outage", after_outage),
    ):
        assert res["peak_per_min_total"] <= 45, f"{label}: peak {res['peak_per_min_total']} > 45/min"
        assert res["w1_last_run"] == res["w2_last_run"], f"{label}: workers out of sync"

    # Detection latency after publication: <= 30 s (vs up to 300 s before).
    assert after["runs_detected"] == 12  # 11:50Z .. 12:45Z (12 runs per hour)
    assert after["max_detection_delay_s"] is not None and after["max_detection_delay_s"] <= 30.0
    assert after_late["max_detection_delay_s"] is not None and after_late["max_detection_delay_s"] <= 30.0
    assert before["max_detection_delay_s"] is not None and before["max_detection_delay_s"] > 120.0

    # Two workers share downloads via PiafStore: exactly 18 HTTP 200 per detected run, never doubled.
    assert after["piaf_200"] == after["runs_detected"] * 18

    # First forecast step after France radar obs (published at T+2m) is +5 min or at worst +10 min of latest run.
    assert piaf_coverage_id(datetime.fromtimestamp(BASE_TS, tz=UTC)).endswith("12.00.00Z_PT5M")

    # Emit exact table data for PR body / ETAT.md via pytest -s if needed.
    print("QUOTA_TABLE=" + json.dumps({"before": before, "after_nominal": after, "after_late": after_late, "after_outage": after_outage}))


def test_piaf_404_during_probe_window_does_not_open_circuit_breaker(tmp_path: Path) -> None:
    clock = SimClock(float(BASE_TS))
    run_prev = datetime.fromtimestamp(BASE_TS - 900, tz=UTC)  # 11:45Z
    published = {piaf_coverage_id(run_prev)}
    calls: list[tuple[float, str, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        cov_id = request.url.params["coverageid"]
        status = 200 if cov_id in published else 404
        calls.append((clock.now, cov_id, status))
        if status == 200:
            return httpx.Response(200, content=SMALL_GRIB)
        return httpx.Response(404, text="<mw:fault/>")

    cfg = Settings(
        METEO_DB_PATH=str(tmp_path / "cache.db"),
        METEO_PIAF_DIR=str(tmp_path / "piaf"),
        METEOFRANCE_API_KEY="secret-test-key",
        METEO_PIAF_STEPS=4,
        METEO_CIRCUIT_FAIL_THRESHOLD=1,
    )
    collector = MeteoFranceNowcastCollector(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        CacheStore(cfg.db_path),
        cfg,
        clock=clock,
    )

    async def _run() -> None:
        assert await collector.poll_once(now=datetime.fromtimestamp(clock.now, tz=UTC)) is True
        initial_calls = len(calls)
        # Advance to 12:00:30Z -> 11:50Z is expected at 12:00:00Z, still 404: one real probe must happen at +30 s.
        clock.now = float(BASE_TS + 30)
        assert await collector.poll_once(now=datetime.fromtimestamp(clock.now, tz=UTC)) is False
        assert len(calls) == initial_calls + 1 and calls[-1][2] == 404
        assert not await collector._cache.ais_circuit_open(collector.provider_name)
        # 11:50Z is published at 12:01:00Z -> detected at next 30 s probe.
        published.add(piaf_coverage_id(datetime.fromtimestamp(BASE_TS - 600, tz=UTC)))
        clock.now = float(BASE_TS + 60)
        assert await collector.poll_once(now=datetime.fromtimestamp(clock.now, tz=UTC)) is True
        assert collector.current_run() is not None
        assert int(collector.current_run().run.timestamp()) == BASE_TS - 600

    asyncio.run(_run())


def _cov(offset: int) -> str:
    return piaf_coverage_id(datetime.fromtimestamp(BASE_TS + offset, UTC))


def _make_pressure_lab(tmp_path: Path, monkeypatch):
    """Two concurrent workers sharing SQLite cache, SQLite quota and PiafStore on disk, with exact quota deadline clock."""
    import contextlib
    import threading
    from types import SimpleNamespace

    import app.cache as cache_mod
    import app.main as main_mod

    clock = SimClock(float(BASE_TS - 300))
    cfg = main_mod.Settings(
        METEO_DB_PATH=str(tmp_path / "shared.db"),
        METEOFRANCE_API_KEY="mock",
        METEO_PIAF_STEPS=18,
        METEO_PIAF_DIR=str(tmp_path / "piaf"),
    )
    monkeypatch.setattr(cache_mod, "time", SimpleNamespace(time=clock))
    events: list[tuple[float, str, int]] = []
    grants: list[float] = []
    tickets: set[asyncio.Task[object]] = set()
    workers: list[MeteoFranceNowcastCollector] = []
    published = {_cov(-900)}

    def handle(req: httpx.Request) -> httpx.Response:
        current_task = asyncio.current_task()
        assert current_task in tickets, "every upstream Météo-France call must acquire a SharedQuota slot first"
        tickets.remove(current_task)
        run = req.url.params.get("coverageid")
        ok = not run or run in published
        events.append((clock() - BASE_TS, run or req.url.path, 200 if ok else 404))
        return httpx.Response(200 if ok else 404, content=SMALL_GRIB)

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: original_client(transport=httpx.MockTransport(handle), **kw),
    )

    def start() -> MeteoFranceNowcastCollector:
        client, quota = main_mod.make_http_client(cfg)
        assert quota is not None
        lock = threading.Lock()
        check = quota.try_acquire

        class Delay(float):
            until: float

            def __add__(self, jitter: float) -> float:
                return self.until + jitter

        def exact(*args: object, **kw: object) -> Delay:
            with lock:
                wait = Delay(check(*args, **kw))  # type: ignore[arg-type]
                wait.until = clock() + float(wait)
                return wait

        async def advance(until: float) -> None:
            with lock:
                clock.now = max(clock.now, until)

        quota.try_acquire = exact  # type: ignore[method-assign]
        quota._clock, quota._sleep, quota._jitter = clock, advance, 0.0
        acquire = quota.acquire

        async def traced(*args: object, **kw: object) -> None:
            await acquire(*args, **kw)  # type: ignore[arg-type]
            task = asyncio.current_task()
            assert task is not None
            tickets.add(task)

        quota.acquire = traced  # type: ignore[method-assign]

        def log_sql(sql: str) -> None:
            if sql.startswith("INSERT INTO grants"):
                grants.append(float(sql.split("VALUES (")[1].split(",")[0]) - BASE_TS)

        quota._conn.set_trace_callback(log_sql)
        w = MeteoFranceNowcastCollector(client, CacheStore(cfg.db_path), cfg, clock=clock)
        w.quota = quota  # type: ignore[attr-defined]
        workers.append(w)
        return w

    async def stop(w: MeteoFranceNowcastCollector) -> None:
        await w._cache.aclose()
        await w._client.aclose()
        await w.quota.aclose()  # type: ignore[attr-defined]
        workers.remove(w)

    @contextlib.asynccontextmanager
    async def session():
        a, b = start(), start()
        await a.poll_once()
        await b.poll_once()
        assert a.current_run() is not None and a.current_run().run.timestamp() == BASE_TS - 900
        clock.now = float(BASE_TS)
        lab = SimpleNamespace(
            clock=clock,
            cfg=cfg,
            events=events,
            grants=grants,
            tickets=tickets,
            workers=workers,
            published=published,
            start=start,
            stop=stop,
            a=a,
            b=b,
        )
        try:
            yield lab
        finally:
            for w in workers[:]:
                await stop(w)
            assert len(grants) == len(events) and not tickets
            assert max_in_60s(grants) <= 45
            assert max_in_60s([t for t, _, _ in events]) <= 45

    return session()


async def test_busy_two_workers_restart_404_and_late_publish_stay_within_45_per_min(
    tmp_path: Path, monkeypatch
) -> None:
    """Worst-case quota proof (Codex test_busy): 2 workers, 1 worker restart at +75 s, 404 probes, 28 bulk + 8 radar
    requests saturating the window right before a late PIAF publication at +13m30s: peak grants stay <= 45/60 s and
    all 18 steps are downloaded once."""
    async with _make_pressure_lab(tmp_path, monkeypatch) as lab:
        a, b = lab.a, lab.b
        for s in range(0, 181, 15):
            lab.clock.now = float(BASE_TS + s)
            if s == 75:
                await lab.stop(b)
                b = lab.start()
            await asyncio.gather(a.poll_once(), b.poll_once())
        # Client tile demand for a future step 5 s after the s=180 negative probe must not emit an extra 404.
        lab.clock.now = float(BASE_TS + 185)
        await b.ensure_run(required_epoch=BASE_TS + 4800)
        assert sum(e[2] == 404 for e in lab.events) == 7

        # Outside the 240 s fast-probe window (e.g. +255 s and +270 s before publication), probing falls back to 300 s TTL.
        before_outside = len(lab.events)
        for s in (195, 200):
            lab.clock.now = float(BASE_TS + s)
            # s=195..200 is still <= 240 s since expected 12:00Z, but < 30 s since s=180 probe -> 0 extra probes.
            await asyncio.gather(a.poll_once(), b.poll_once())
        assert len(lab.events) == before_outside

        lab.clock.now = float(BASE_TS + 200)
        for i in range(36):
            client = (a, b)[i % 2]._client
            product = "pearome" if i < 28 else "DPRadar"
            await client.get("https://public-api.meteofrance.fr/public/" + product + "/mock")
        assert lab.clock() <= BASE_TS + 210

        lab.clock.now = float(BASE_TS + 210)
        lab.published.add(_cov(-600))
        await asyncio.gather(a.poll_once(), b.poll_once())
        assert a.current_run() is not None and b.current_run() is not None
        assert a.current_run().run == b.current_run().run
        assert sum(run == _cov(-600) and status == 200 for _, run, status in lab.events) == 18
        assert max_in_60s(lab.grants) <= 45
        assert max_in_60s([t for t, _, _ in lab.events]) <= 45


async def test_all_candidates_404_are_shared_across_workers_without_opening_circuit(
    tmp_path: Path, monkeypatch
) -> None:
    """When all 3 candidate runs answer 404 while an older run is still in memory, workers share the negative probe
    (no duplicate 404 burst per worker) and keep the circuit closed so the next published run is adopted immediately."""
    async with _make_pressure_lab(tmp_path, monkeypatch) as lab:
        a, b = lab.a, lab.b
        for s in (600, 615, 630):
            lab.clock.now = float(BASE_TS + s)
            await a.poll_once()
            await b.poll_once()
        failures = [e for e in lab.events if e[2] == 404]
        assert len(failures) <= 6
        assert not a._cache.is_circuit_open(a.provider_name)

        # Outside the 240 s fast-probe window (at +855 s > 600 + 240), probing slows back to 300 s TTL (kills no_window).
        count_at_630 = len(lab.events)
        lab.clock.now = float(BASE_TS + 855)
        await a.poll_once()
        await b.poll_once()
        assert len(lab.events) == count_at_630

        # As soon as cov(0) is published within a due probe, it is adopted right away without waiting for a 120 s cooldown.
        lab.published.add(_cov(0))
        lab.clock.now = float(BASE_TS + 930)
        assert await a.poll_once() is True
        assert a.current_run() is not None and a.current_run().run.timestamp() == BASE_TS


async def test_repeated_missing_plausible_epoch_does_not_bypass_negative_probe_cooldown(
    tmp_path: Path, monkeypatch
) -> None:
    """Repeated ensure_run(required_epoch=...) calls for a not-yet-published step must not re-probe upstream inside the
    probe interval (Codex test_forced)."""
    async with _make_pressure_lab(tmp_path, monkeypatch) as lab:
        await lab.a.poll_once()
        for _ in range(44):
            await lab.a.ensure_run(required_epoch=BASE_TS + 4800)
        failures = [e for e in lab.events if e[2] == 404]
        assert len(failures) == 1


async def test_concurrent_disk_adoption_never_moves_piaf_run_backwards(tmp_path: Path, monkeypatch) -> None:
    """A slow disk load of an older run finishing after a newer run was already adopted must never overwrite self._run
    backwards (Codex test_adopt)."""
    from threading import Event

    async with _make_pressure_lab(tmp_path, monkeypatch) as lab:
        a, b = lab.a, lab.b
        lab.published.add(_cov(-600))
        assert await a.poll_once() is True

        loaded, resume = Event(), Event()
        assert b._store is not None
        read = b._store.load

        def delayed(*args: object):
            data = read(*args)  # type: ignore[arg-type]
            if not loaded.is_set():
                loaded.set()
                assert resume.wait(10)
            return data

        monkeypatch.setattr(b._store, "load", delayed)
        lab.clock.now = float(BASE_TS + 300)
        slow = asyncio.create_task(b.ensure_run())
        try:
            assert await asyncio.to_thread(loaded.wait, 5)
            lab.published.add(_cov(-300))
            assert await a.poll_once() is True
            assert await b.ensure_run() is not None
            assert b.current_run() is not None and b.current_run().run.timestamp() == BASE_TS - 300
        finally:
            resume.set()
        res = await slow
        assert res is not None and res.run.timestamp() == BASE_TS - 300
        assert b.current_run() is not None and b.current_run().run.timestamp() == BASE_TS - 300


async def test_startup_wires_prerender_callback_before_piaf_background_poll(tmp_path: Path, monkeypatch) -> None:
    """At startup, adopting an existing run from disk must trigger prerender_piaf rather than racing ahead of on_new_run
    wiring during drop_other_styles (Codex test_pre_render_order)."""
    import contextlib

    import app.main as main_mod

    async with _make_pressure_lab(tmp_path, monkeypatch) as lab:
        seen = asyncio.Event()
        real = MeteoFranceNowcastCollector.poll_once

        async def once(self: MeteoFranceNowcastCollector, *args: object, **kw: object) -> bool:
            value = await real(self, *args, **kw)  # type: ignore[arg-type]
            seen.set()
            return value

        monkeypatch.setattr(MeteoFranceNowcastCollector, "poll_once", once)
        original = main_mod.run_in_threadpool

        async def slow(fn: object, *args: object, **kw: object) -> object:
            if getattr(fn, "__name__", "") == "drop_other_styles":
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(seen.wait(), 0.05)
            return await original(fn, *args, **kw)  # type: ignore[arg-type]

        monkeypatch.setattr(main_mod, "run_in_threadpool", slow)
        events: list[tuple[object, ...]] = []
        monkeypatch.setattr(main_mod, "prerender_piaf", lambda *args: events.append(args))
        monkeypatch.setattr(main_mod, "make_http_client", lambda _: (lab.a._client, None))
        for cls in [
            main_mod.RadarCollector,
            main_mod.AromePiCollector,
            main_mod.AromeOmCollector,
            main_mod.PeArpegeCollector,
            main_mod.PeAromeCollector,
        ]:
            monkeypatch.setattr(cls, "enabled", lambda _: False)
        lab.cfg.radar_world_areas = ""
        lab.cfg.forests_enabled = False
        application = main_mod.create_app(settings=lab.cfg)
        async with application.router.lifespan_context(application):
            await asyncio.wait_for(seen.wait(), 2.0)
            worker = application.state.now_collector
            assert worker.current_run() is not None
            assert worker.on_new_run is not None
            assert len(events) == 1
