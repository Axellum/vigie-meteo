"""Deterministic tests verifying SQLite, heavy decoder/encoder/FS offloads, and store thread safety."""

from __future__ import annotations

import asyncio
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from app.aromeom_grid import TERRITORIES, AromeOmRun, AromeOmStore, Crop, windows_of
from app.aromepi_grid import STEPS as AROMEPI_STEPS
from app.aromepi_grid import AromePiRun, Geometry
from app.cache import CacheStore
from app.collectors.aromeom import AromeOmCollector
from app.collectors.aromepi import AromePiCollector, AromePiStore
from app.collectors.ensemble import AROME_PRODUCTS, PeAromeCollector, ProbabilityStore
from app.collectors.grib2 import LatLonGrid
from app.collectors.meteofrance import MeteoFranceNowcastCollector
from app.collectors.radar import RadarCollector, RadarStore
from app.collectors.radar_world import GeoMetCollector, OperaCollector
from app.config import Settings
from app.ensemble_grid import GridGeometry, ProbabilityRun
from app.main import create_app
from app.quota import SharedQuota
from app.radar_grid import ANTILLES, METROPOLE, RadarFrame
from app.radar_nowcast import NowcastStore
from app.radar_world import EUROPE, NORTH_AMERICA
from app.tile_store import Prerenderer, PrerenderStats, TileStore
from tests.radar_h5 import PROJDEFS, make_h5


async def _asgi_get(app: Any, path: str, query_string: bytes = b"") -> tuple[int, dict[str, str], bytes]:
    """Invoke an ASGI app directly on the current asyncio loop (respecting `_block_real_network`)."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string,
        "headers": [],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent = False
    status = 500
    headers: dict[str, str] = {}
    body = bytearray()

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status, headers
        if message["type"] == "http.response.start":
            status = int(message["status"])
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in message.get("headers", [])}
        elif message["type"] == "http.response.body":
            body.extend(message.get("body", b""))

    await app(scope, receive, send)
    return status, headers, bytes(body)


async def _wait_entered(entered: threading.Event, task: asyncio.Task[Any]) -> None:
    for _ in range(400):
        if entered.is_set():
            return
        if task.done():
            task.result()
            raise AssertionError("Task finished without entering worker thread barrier")
        await asyncio.sleep(0.005)
    raise AssertionError("Timed out waiting for worker thread barrier")


async def _assert_non_blocking(run_coro: Any, entered: threading.Event, release: threading.Event) -> Any:
    """Verify `run_coro` yields to a concurrent event-loop heartbeat while `release` blocks the worker thread."""
    ticks = 0
    heartbeat_done = False

    async def heartbeat() -> None:
        nonlocal ticks, heartbeat_done
        for _ in range(5):
            ticks += 1
            await asyncio.sleep(0)
        heartbeat_done = True

    task = asyncio.create_task(run_coro)
    try:
        await _wait_entered(entered, task)
        await heartbeat()
        assert heartbeat_done and ticks == 5
        assert not task.done()
    finally:
        release.set()
    return await task


# ------------------------------------------------------------------------------------------------ SQLite offloads


async def test_cache_store_and_asgi_health_do_not_block_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop_tid = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()

    settings = Settings(
        METEO_DB_PATH=str(tmp_path / "app.db"),
        OPEN_METEO_BASE_URL="http://open-meteo.local:8080",
        OPEN_METEO_FALLBACK_URL=None,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(404)))
    app = create_app(settings=settings, http_client=client)

    async with app.router.lifespan_context(app):
        cache: CacheStore = app.state.cache
        orig_ping = cache.ping

        def blocked_ping() -> bool:
            assert threading.get_ident() != loop_tid
            entered.set()
            assert release.wait(timeout=3.0)
            return orig_ping()

        monkeypatch.setattr(cache, "ping", blocked_ping)

        async def run_health() -> tuple[int, dict[str, str], bytes]:
            return await _asgi_get(app, "/v1/health")

        async def probe_concurrent_route() -> int:
            status, _, _ = await _asgi_get(app, "/v1/does-not-exist")
            return status

        task = asyncio.create_task(run_health())
        try:
            await _wait_entered(entered, task)
            probe_status = await probe_concurrent_route()
            assert probe_status == 404
            assert not task.done()
        finally:
            release.set()
        health_status, _, health_body = await task
        assert health_status == 200
        assert json.loads(health_body)["db_ok"] is True


async def test_cache_store_concurrent_async_operations(tmp_path: Path) -> None:
    store = CacheStore(str(tmp_path / "concurrent.db"))
    try:

        async def worker(idx: int) -> None:
            key = f"k:{idx}"
            await store.aset_cache(key, "open-meteo", {"idx": idx})
            got = await store.aget_cache(key)
            assert got is not None and got[0] == {"idx": idx}
            await store.aset_ready(f"ready:{idx}", f"body-{idx}".encode(), 9_999_999_999.0)
            ready = await store.aget_ready(f"ready:{idx}", 1_000.0)
            assert ready is not None and ready[0] == f"body-{idx}".encode()
            await store.arecord_failure("p", "err", 5, 60)
            await store.arecord_success("p")

        await asyncio.gather(*(worker(i) for i in range(16)))
        assert await store.aping() is True
    finally:
        await store.aclose()


async def test_shared_quota_acquire_and_hooks_offload_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop_tid = threading.get_ident()
    quota = SharedQuota(str(tmp_path / "quota.db"), limit=10, reserve=2, min_gap=0.0, jitter=0.0)
    try:
        # 1. acquire() offloads try_acquire
        entered = threading.Event()
        release = threading.Event()
        orig_try = quota.try_acquire

        def blocked_try(bulk: bool = False, api: str = "") -> float:
            assert threading.get_ident() != loop_tid
            entered.set()
            assert release.wait(timeout=3.0)
            return orig_try(bulk, api)

        monkeypatch.setattr(quota, "try_acquire", blocked_try)
        await _assert_non_blocking(quota.acquire(bulk=False, api="piaf"), entered, release)
        monkeypatch.setattr(quota, "try_acquire", orig_try)

        # 2. event_hooks() after() offloads refused/recent/answered off the loop thread
        hook_threads: list[int] = []
        orig_refused = quota.refused
        orig_recent = quota.recent
        orig_answered = quota.answered

        def spy_refused(*args: Any, **kwargs: Any) -> tuple[float, int]:
            hook_threads.append(threading.get_ident())
            return orig_refused(*args, **kwargs)

        def spy_recent(*args: Any, **kwargs: Any) -> tuple[int, int]:
            hook_threads.append(threading.get_ident())
            return orig_recent(*args, **kwargs)

        def spy_answered(*args: Any, **kwargs: Any) -> None:
            hook_threads.append(threading.get_ident())
            return orig_answered(*args, **kwargs)

        monkeypatch.setattr(quota, "refused", spy_refused)
        monkeypatch.setattr(quota, "recent", spy_recent)
        monkeypatch.setattr(quota, "answered", spy_answered)

        responses = [httpx.Response(429, headers={"Retry-After": "1"}), httpx.Response(200)]
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: responses.pop(0)),
            event_hooks=quota.event_hooks(),
        ) as client:
            r1 = await client.get("https://public-api.meteofrance.fr/pro/piaf/1.0/wcs/X/GetCoverage")
            assert r1.status_code == 429
            quota.block(0.0, "piaf")  # reset via direct sync helper? block enforces min 1s; clear state directly for 200
            with quota._lock:
                quota._conn.execute("DELETE FROM state")
            r2 = await client.get("https://public-api.meteofrance.fr/pro/piaf/1.0/wcs/X/GetCoverage")
            assert r2.status_code == 200

        assert len(hook_threads) == 3
        assert all(tid != loop_tid for tid in hook_threads)
    finally:
        await quota.aclose()


# ------------------------------------------------------------------------------------------------ PIAF GRIB2 offload


async def test_piaf_grib2_decode_is_offloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loop_tid = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()

    def blocked_decode(_content: bytes) -> LatLonGrid:
        assert threading.get_ident() != loop_tid
        entered.set()
        assert release.wait(timeout=3.0)
        return LatLonGrid(np.zeros((2, 2), dtype=np.float32), 41.0, -6.0, 0.01, 0.01)

    monkeypatch.setattr("app.collectors.meteofrance.decode_latlon_simple", blocked_decode)

    cache = CacheStore(str(tmp_path / "cache.db"))
    settings = Settings(
        METEO_DB_PATH=str(tmp_path / "cache.db"),
        METEOFRANCE_API_KEY="mf-secret",
        PIAF_STEPS=1,
    )
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, content=b"GRIB"))
    async with httpx.AsyncClient(transport=transport) as client:
        collector = MeteoFranceNowcastCollector(client, cache, settings)
        block, status = await _assert_non_blocking(
            collector.get_rain_nowcast(41.0, -6.0, now=datetime(2026, 11, 18, 12, 0, tzinfo=UTC)),
            entered,
            release,
        )
        assert status.status == "fresh"
        assert len(block.slices) == settings.piaf_steps
    await cache.aclose()


# ------------------------------------------------------------------------------------------------ Radar FR + FFT offload


async def test_radar_fr_hdf5_and_nowcast_fft_are_offloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop_tid = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()
    nowcast_tids: list[int] = []
    classify_tids: list[int] = []

    from app.radar_grid import classify as orig_classify
    from app.radar_grid import read_hdf5 as orig_read_hdf5

    def spy_read_hdf5(content: bytes, area: Any = METROPOLE) -> tuple[datetime, np.ndarray]:
        assert threading.get_ident() != loop_tid
        entered.set()
        assert release.wait(timeout=3.0)
        return orig_read_hdf5(content, area)

    def spy_classify(values: np.ndarray) -> np.ndarray:
        classify_tids.append(threading.get_ident())
        return orig_classify(values)

    monkeypatch.setattr("app.collectors.radar.read_hdf5", spy_read_hdf5)
    monkeypatch.setattr("app.collectors.radar.classify", spy_classify)

    end = datetime(2026, 11, 18, 8, 25, tzinfo=UTC)
    h5_bytes = make_h5(
        np.zeros((ANTILLES.rows, ANTILLES.cols), dtype=np.uint16),
        end=("20261118", "082500"),
        projdef=PROJDEFS["antilles"],
        area=ANTILLES,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/produit"):
            return httpx.Response(200, content=h5_bytes)
        return httpx.Response(200, json={"links": [{"validity_time": "2026-11-18T08:25:00Z"}]})

    store = RadarStore(tmp_path / "radar", keep_seconds=3600, area=ANTILLES)
    nowcast = NowcastStore(tmp_path / "nowcast", area=ANTILLES)
    orig_add = nowcast.add

    def spy_add(epoch: int, data: np.ndarray, now: float) -> dict:
        nowcast_tids.append(threading.get_ident())
        return orig_add(epoch, data, now)

    monkeypatch.setattr(nowcast, "add", spy_add)

    settings = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="mf-secret")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        collector = RadarCollector(client, store, settings, area=ANTILLES, nowcast=nowcast)
        ok = await _assert_non_blocking(collector.refresh(now=end.timestamp() + 400), entered, release)
        assert ok is True
        assert classify_tids and classify_tids[0] != loop_tid
        assert nowcast_tids and nowcast_tids[0] != loop_tid


# ------------------------------------------------------------------------------------------------ Radar World offload


@pytest.mark.parametrize(
    ("collector_cls", "area", "patch_target", "handler_kind"),
    [
        (OperaCollector, EUROPE, "app.collectors.radar_world.decode_opera", "opera"),
        (GeoMetCollector, NORTH_AMERICA, "app.collectors.radar_world.decode_geomet", "geomet"),
    ],
)
async def test_world_radar_decoders_are_offloaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    collector_cls: type[OperaCollector] | type[GeoMetCollector],
    area: Any,
    patch_target: str,
    handler_kind: str,
) -> None:
    loop_tid = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()
    end = datetime(2026, 11, 30, 9, 36, tzinfo=UTC)

    def blocked_decode(*_args: Any, **_kwargs: Any) -> RadarFrame:
        assert threading.get_ident() != loop_tid
        entered.set()
        assert release.wait(timeout=3.0)
        return RadarFrame(end=end, classes=np.zeros((16, 16), dtype=np.uint8), area=area)

    monkeypatch.setattr(patch_target, blocked_decode)

    def handler(request: httpx.Request) -> httpx.Response:
        if handler_kind == "opera":
            if "collections/observations" in request.url.path:
                return httpx.Response(
                    200,
                    json={"links": [{"href": "https://example.test/OPERA@20261130T0936@0@DBZH.h5"}]},
                )
            return httpx.Response(200, content=b"H5")
        if request.url.params.get("request") == "GetCapabilities":
            return httpx.Response(200, text='<Dimension name="time" default="2026-11-30T09:36:00Z"/>')
        return httpx.Response(200, content=b"PNG")

    store = RadarStore(tmp_path / handler_kind, keep_seconds=3600, area=area)
    settings = Settings(METEO_DB_PATH=str(tmp_path / "c.db"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        collector = collector_cls(client, store, settings, area=area)
        ok = await _assert_non_blocking(collector.refresh(now=end.timestamp() + 400), entered, release)
        assert ok is True


# ------------------------------------------------------------------------------------------------ AROME-PI / Ensemble / AROME-OM offloads


async def test_aromepi_save_is_offloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loop_tid = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()

    store = AromePiStore(tmp_path / "aromepi")
    orig_save = store.save

    def blocked_save(run: AromePiRun) -> None:
        assert threading.get_ident() != loop_tid
        entered.set()
        assert release.wait(timeout=3.0)
        orig_save(run)

    monkeypatch.setattr(store, "save", blocked_save)

    run_dt = datetime(2026, 11, 18, 9, 0, tzinfo=UTC)
    geom = Geometry(41.0, -6.0, 0.04, 0.04, 4, 4)

    async def fake_exists(_run: datetime) -> bool:
        return True

    async def fake_download(run: datetime) -> AromePiRun:
        shape = (AROMEPI_STEPS, 4, 4)
        return AromePiRun(
            run=run,
            geometry=geom,
            gust_kmh=np.zeros(shape, dtype=np.uint8),
            hail=np.zeros(shape, dtype=np.float16),
            visibility_m=np.full(shape, 20000, dtype=np.uint16),
            ptype=np.zeros(shape, dtype=np.uint8),
            rain_mm=np.zeros(shape, dtype=np.float16),
        )

    settings = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="mf-secret")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(404))) as client:
        collector = AromePiCollector(client, store, settings)
        monkeypatch.setattr(collector, "_exists", fake_exists)
        monkeypatch.setattr(collector, "_download", fake_download)
        ok = await _assert_non_blocking(
            collector.refresh(now=(run_dt.timestamp() + 3600)),
            entered,
            release,
        )
        assert ok is True


async def test_ensemble_load_pieces_and_save_are_offloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop_tid = threading.get_ident()
    load_tids: list[int] = []
    entered = threading.Event()
    release = threading.Event()

    store = ProbabilityStore(tmp_path / "pearome")
    orig_load_pieces = store.load_pieces
    orig_save = store.save

    def spy_load_pieces(epoch: int) -> dict[str, np.ndarray]:
        load_tids.append(threading.get_ident())
        return orig_load_pieces(epoch)

    def blocked_save(run: ProbabilityRun) -> None:
        assert threading.get_ident() != loop_tid
        entered.set()
        assert release.wait(timeout=3.0)
        orig_save(run)

    monkeypatch.setattr(store, "load_pieces", spy_load_pieces)
    monkeypatch.setattr(store, "save", blocked_save)

    run_dt = datetime(2026, 11, 18, 9, 0, tzinfo=UTC)
    settings = Settings(
        METEO_DB_PATH=str(tmp_path / "c.db"),
        METEOFRANCE_API_KEY="mf-secret",
        PEAROME_REQUESTS_PER_MINUTE=6000,
    )
    grid = LatLonGrid(np.zeros((4, 4), dtype=np.float32), 41.0, -6.0, 0.025, 0.025)

    async def fake_run_listed(_run: datetime) -> bool:
        return True

    async def fake_grid(*_args: Any, **_kwargs: Any) -> LatLonGrid:
        return grid

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(404))) as client:
        collector = PeAromeCollector(client, store, settings)
        monkeypatch.setattr(collector, "_run_listed", fake_run_listed)
        monkeypatch.setattr(collector, "_grid", fake_grid)
        ok = await _assert_non_blocking(
            collector.refresh(now=run_dt.timestamp() + 10_800),
            entered,
            release,
        )
        assert ok is True
        assert load_tids and all(tid != loop_tid for tid in load_tids)
        assert len(AROME_PRODUCTS) == 7


async def test_aromeom_finish_is_offloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loop_tid = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()

    store = AromeOmStore(tmp_path / "aromeom")
    orig_finish = store.finish

    def blocked_finish(epoch: int, crops: dict[str, Crop]) -> None:
        assert threading.get_ident() != loop_tid
        entered.set()
        assert release.wait(timeout=3.0)
        orig_finish(epoch, crops)

    monkeypatch.setattr(store, "finish", blocked_finish)

    run_dt = datetime(2026, 11, 18, 0, 0, tzinfo=UTC)
    settings = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="mf-secret")

    async def fake_listed(_run: datetime) -> bool:
        return True

    async def fake_download_territory(_run: datetime, territory: Any, work: Path) -> dict[str, Crop]:
        work.mkdir(parents=True, exist_ok=True)
        out: dict[str, Crop] = {}
        for w in windows_of(territory.key):
            np.save(work / f"{w.name}.npy", np.zeros((2, 2, 2, 8), dtype=np.float16))
            out[w.name] = Crop(0, 2, 0, 2, w.lat[0], w.lon[0], 0.025, 0.025)
        return out

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(404))) as client:
        collector = AromeOmCollector(client, store, settings)
        monkeypatch.setattr(collector, "_listed", fake_listed)
        monkeypatch.setattr(collector, "_download_territory", fake_download_territory)
        ok = await _assert_non_blocking(
            collector.refresh(now=run_dt.timestamp() + 36_000),
            entered,
            release,
        )
        assert ok is True
        assert len(TERRITORIES) == 5


# ------------------------------------------------------------------------------------------------ Store thread safety


async def test_stores_and_prerenderer_are_thread_safe_under_concurrency(tmp_path: Path) -> None:
    # 1. RadarStore + RadarFrame.pooled
    r_store = RadarStore(tmp_path / "radar", keep_seconds=3600, memory_frames=2, area=ANTILLES)
    e1, e2, e3 = 1_700_000_000, 1_700_000_300, 1_700_000_600
    for ep in (e1, e2, e3):
        classes = np.ones((ANTILLES.rows, ANTILLES.cols), dtype=np.uint8)
        r_store.save(RadarFrame(end=datetime.fromtimestamp(ep, tz=UTC), classes=classes, area=ANTILLES))

    shared_frame = r_store.load(e3)
    assert shared_frame is not None

    def radar_worker(idx: int) -> None:
        ep = (e1, e2, e3)[idx % 3]
        f = r_store.load(ep)
        if f is not None:
            _ = f.pooled(2)
            _ = f.pooled(4)
        _ = shared_frame.pooled(8)
        if idx % 5 == 0:
            r_store.purge(e2 + 3600)

    await asyncio.gather(*(asyncio.to_thread(radar_worker, i) for i in range(24)))

    # 2. NowcastStore concurrent load / add / purge
    n_store = NowcastStore(tmp_path / "nowcast", area=ANTILLES)
    raw = np.zeros((ANTILLES.rows, ANTILLES.cols), dtype=np.uint16)

    def nowcast_worker(idx: int) -> None:
        ep = e1 + (idx % 3) * 300
        if idx % 4 == 0:
            n_store.add(ep, raw, float(ep))
        else:
            _ = n_store.load(ep)
            _ = n_store.forecast(14.65, -61.02, float(e2))

    await asyncio.gather(*(asyncio.to_thread(nowcast_worker, i) for i in range(16)))

    # 3. AromeOmStore / AromePiStore / ProbabilityStore concurrent latest()
    om_store = AromeOmStore(tmp_path / "om")
    om_work = om_store.work_dir(e1)
    om_work.mkdir(parents=True, exist_ok=True)
    np.save(om_work / "guyane.npy", np.zeros((2, 2, 2, 8), dtype=np.float16))
    om_store.finish(e1, {"guyane": Crop(0, 2, 0, 2, 2.0, -54.0, 0.025, 0.025)})
    om_runs = await asyncio.gather(*(asyncio.to_thread(om_store.latest_runs, 2) for _ in range(12)))
    assert all(len(runs) == 1 and isinstance(runs[0], AromeOmRun) for runs in om_runs)

    pi_store = AromePiStore(tmp_path / "pi")
    shape = (AROMEPI_STEPS, 4, 4)
    pi_store.save(
        AromePiRun(
            run=datetime.fromtimestamp(e1, tz=UTC),
            geometry=Geometry(41.0, -6.0, 0.04, 0.04, 4, 4),
            gust_kmh=np.zeros(shape, dtype=np.uint8),
            hail=np.zeros(shape, dtype=np.float16),
            visibility_m=np.zeros(shape, dtype=np.uint16),
            ptype=np.zeros(shape, dtype=np.uint8),
            rain_mm=np.zeros(shape, dtype=np.float16),
        )
    )
    pi_runs = await asyncio.gather(*(asyncio.to_thread(pi_store.latest) for _ in range(12)))
    assert all(r is pi_runs[0] and r is not None for r in pi_runs)

    prob_store = ProbabilityStore(tmp_path / "prob")
    prob_store.save(
        ProbabilityRun(
            run=datetime.fromtimestamp(e1, tz=UTC),
            geometry=GridGeometry(41.0, -6.0, 0.025, 0.025, 4, 4, 2),
            hours={"rain_1mm": (3,)},
            layers={"rain_1mm": np.zeros((1, 2, 2), dtype=np.uint8)},
        )
    )
    prob_runs = await asyncio.gather(*(asyncio.to_thread(prob_store.latest) for _ in range(12)))
    assert all(r is prob_runs[0] and r is not None for r in prob_runs)

    # 4. Prerenderer snapshot_last under concurrent _report mutations
    prerenderer = Prerenderer(TileStore(None))
    try:

        def prerender_worker(idx: int) -> None:
            if idx % 2 == 0:
                prerenderer._report(f"radar-{idx % 4}", str(e1 + idx), PrerenderStats(tiles=10))
            else:
                snap = prerenderer.snapshot_last()
                assert isinstance(snap, dict)

        await asyncio.gather(*(asyncio.to_thread(prerender_worker, i) for i in range(40)))
    finally:
        prerenderer.close()
