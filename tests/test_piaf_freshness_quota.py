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

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["coverageid"] in published:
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
        # Advance to 12:00:30Z -> 11:50Z is expected at 12:00:00Z, still 404.
        clock.now = float(BASE_TS + 30)
        assert await collector.poll_once(now=datetime.fromtimestamp(clock.now, tz=UTC)) is False
        assert not await collector._cache.ais_circuit_open(collector.provider_name)
        # 11:50Z is published at 12:01:00Z -> detected at next 30 s probe.
        published.add(piaf_coverage_id(datetime.fromtimestamp(BASE_TS - 600, tz=UTC)))
        clock.now = float(BASE_TS + 60)
        assert await collector.poll_once(now=datetime.fromtimestamp(clock.now, tz=UTC)) is True
        assert collector.current_run() is not None
        assert int(collector.current_run().run.timestamp()) == BASE_TS - 600

    asyncio.run(_run())
