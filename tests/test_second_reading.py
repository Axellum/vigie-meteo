"""Pannes à mi-chemin : fichier coupé, base occupée, disque plein, source en retard sur ce qu'elle annonce (sans réseau)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest

from app.cache import CacheStore
from app.collectors import aromeom as aromeom_module
from app.collectors.aromeom import AromeOmCollector, RunIncompleteError
from app.collectors.aromepi import AromePiCollector, AromePiStore
from app.collectors.ensemble import PeAromeCollector, ProbabilityStore
from app.collectors.grib2 import LatLonGrid
from app.collectors.meteofrance import MeteoFranceNowcastCollector, piaf_coverage_id
from app.collectors.radar import FIRST_TRY_AFTER_S, RadarCollector, RadarStore
from app.collectors.radar_world import OperaCollector
from app.config import Settings
from app.piaf_store import PiafStore
from app.radar_world import EUROPE
from tests import test_aromeom, test_aromepi, test_ensemble, test_radar
from tests.piaf_grib import encode
from tests.radar_h5 import make_h5

RUN = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
GRIB = encode(np.zeros((4, 4), dtype=np.float64), la1=45.0, lo1=0.0, step=1.0, north_to_south=True)


# ------------------------------------------------------------------------------------------------ la base SQLite

WRITES: dict[str, Callable[[CacheStore], object]] = {
    "set_cache": lambda store: store.set_cache("k", "p", {"v": 1}),
    "set_ready": lambda store: store.set_ready("k", b"x", 1e12),
    "purge_older_than": lambda store: store.purge_older_than(0),
    "record_success": lambda store: store.record_success("p"),
    "record_failure": lambda store: store.record_failure("p", "panne", 3, 60),
}


@pytest.mark.parametrize("write", WRITES)
def test_a_write_refused_by_a_busy_database_leaves_no_transaction_open(tmp_path: Path, write: str) -> None:
    path = str(tmp_path / "c.db")
    store, other = CacheStore(path), CacheStore(path)  # les deux processus
    other.set_cache("shared", "p", "avant")
    store._conn.execute("PRAGMA busy_timeout = 20")
    other._conn.execute("BEGIN IMMEDIATE")
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        WRITES[write](store)
    other._conn.rollback()
    assert not store._conn.in_transaction
    assert store.get_cache("shared")[0] == "avant"  # type: ignore[index]
    other.set_cache("shared", "p", "après")
    assert store.get_cache("shared")[0] == "après"  # type: ignore[index]  # une transaction oubliée figerait la lecture à « avant »
    WRITES[write](store)
    store.close()
    other.close()


# ------------------------------------------------------------------------------------------------ les fichiers abîmés


def _truncate(path: Path) -> None:
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])


def _scramble(path: Path) -> None:
    """Le fichier garde sa table et sa taille, mais les données compressées de son plus gros tableau sont fausses."""
    with zipfile.ZipFile(path) as archive:
        info = max(archive.infolist(), key=lambda i: i.compress_size)
    raw = bytearray(path.read_bytes())
    begin = info.header_offset + 30 + int.from_bytes(raw[info.header_offset + 26 : info.header_offset + 28], "little")
    begin += int.from_bytes(raw[info.header_offset + 28 : info.header_offset + 30], "little")
    raw[begin : begin + info.compress_size] = b"\xff" * info.compress_size
    path.write_bytes(raw)


@pytest.mark.parametrize("damage", [_truncate, _scramble])
@pytest.mark.parametrize("kind", ["aromepi", "ensemble"])
def test_a_damaged_newest_run_gives_way_to_the_previous_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, damage: Callable[[Path], None]
) -> None:
    store = AromePiStore(tmp_path) if kind == "aromepi" else ProbabilityStore(tmp_path)
    make_run = test_aromepi.make_run if kind == "aromepi" else test_ensemble.make_run
    newer = RUN + timedelta(hours=6)
    for run in (RUN, newer):
        store.save(make_run(run))  # type: ignore[arg-type]
    damage(tmp_path / f"{int(newer.timestamp())}.npz")
    loads: list[int] = []
    real = store.load

    def load(epoch: int) -> object:
        loads.append(epoch)
        return real(epoch)

    monkeypatch.setattr(store, "load", load)
    served = store.latest()
    assert served is not None and served.run == RUN
    assert store.latest() is served
    assert loads.count(int(RUN.timestamp())) == 1  # le run servi n'est pas relu du disque à chaque requête


def test_a_piaf_file_with_wrong_bytes_is_unreadable_not_a_crash(tmp_path: Path) -> None:
    store = PiafStore(tmp_path, keep_runs=2)
    rng = np.random.default_rng(1)
    store.save(RUN, [LatLonGrid(rng.random((60, 60)), 45.0, 0.0, 0.01, 0.01) for _ in range(2)])
    epoch = int(RUN.timestamp())
    assert store.load(epoch, 2) is not None
    _scramble(store._path(epoch))
    assert store.load(epoch, 2) is None


async def test_a_cut_list_of_windows_does_not_block_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = aromeom_module.AromeOmStore(tmp_path / "aromeom")
    async with httpx.AsyncClient() as client:
        collector = AromeOmCollector(client, store, test_aromeom.settings_for(tmp_path))
        asked: list[str] = []

        async def territory(run: datetime, territory: aromeom_module.Territory, work: Path) -> dict:
            asked.append(territory.key)
            raise RunIncompleteError("pas encore publié")

        monkeypatch.setattr(collector, "_download_territory", territory)
        work = store.work_dir(int(RUN.timestamp()))
        work.mkdir(parents=True)
        (work / "crops.json").write_text('{"guadeloupe-martinique": {"j0": 1', encoding="utf-8")
        with pytest.raises(RunIncompleteError):  # le run est repris, au lieu d'échouer sur le fichier à chaque essai
            await collector._download(RUN)
        assert asked == [aromeom_module.TERRITORIES[0].key]


async def test_a_full_disk_does_not_lose_the_windows_already_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = aromeom_module.AromeOmStore(tmp_path / "aromeom")
    async with httpx.AsyncClient() as client:
        collector = AromeOmCollector(client, store, test_aromeom.settings_for(tmp_path))
        crop = aromeom_module.Crop(j0=0, j1=2, i0=0, i1=2, lat0=0.0, lon0=0.0, dlat=0.1, dlon=0.1)

        async def territory(run: datetime, territory: aromeom_module.Territory, work: Path) -> dict:
            work.mkdir(parents=True, exist_ok=True)
            return {w.name: crop for w in aromeom_module.windows_of(territory.key)}

        real, writes = Path.write_text, []

        def write_text(self: Path, data: str, *args: object, **kwargs: object) -> int:
            writes.append(self.name)
            if len(writes) == 2:  # le disque se remplit au milieu de la deuxième écriture
                real(self, data[: len(data) // 2], *args, **kwargs)  # type: ignore[arg-type]
                raise OSError(28, "No space left on device")
            return real(self, data, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(collector, "_download_territory", territory)
        monkeypatch.setattr(Path, "write_text", write_text)
        with pytest.raises(OSError, match="No space"):
            await collector._download(RUN)
        saved = json.loads((store.work_dir(int(RUN.timestamp())) / "crops.json").read_text(encoding="utf-8"))
        assert set(saved) == {w.name for w in aromeom_module.windows_of(aromeom_module.TERRITORIES[0].key)}


# ------------------------------------------------------------------------------------------------ PIAF en panne


def piaf(tmp_path: Path, portal: Callable, clock: list[float]) -> MeteoFranceNowcastCollector:
    cfg = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="essai", METEO_PIAF_STEPS=12)  # type: ignore[call-arg]
    client = httpx.AsyncClient(transport=httpx.MockTransport(portal))
    return MeteoFranceNowcastCollector(client, CacheStore(cfg.db_path), cfg, clock=lambda: clock[0])


@pytest.mark.parametrize("error", ["portal", "disk"])
async def test_visitors_do_not_multiply_the_retries_of_a_failing_portal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    asked: list[float] = []
    down = [False]

    def portal(request: httpx.Request) -> httpx.Response:
        if down[0]:
            asked.append(clock[0])
            return httpx.Response(502)
        return httpx.Response(200, content=GRIB) if request.url.params["coverageid"] == piaf_coverage_id(RUN) else httpx.Response(404)

    clock = [(RUN + timedelta(minutes=12)).timestamp()]
    collector = piaf(tmp_path, portal, clock)
    assert (await collector.ensure_run()).run == RUN  # type: ignore[union-attr]
    down[0] = True
    if error == "disk":
        async def broken(*_: object, **__: object) -> None:
            asked.append(clock[0])
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(collector, "_load_locked", broken)

    async def visitors(minutes: float) -> None:
        clock[0] = (RUN + timedelta(minutes=minutes)).timestamp()
        for k in range(15):
            block, _ = await collector.get_rain_nowcast(43.0 + k / 100, minutes / 10, now=datetime.fromtimestamp(clock[0], tz=UTC))
            assert len(block.slices) == 12  # la carte en mémoire sert encore
            if collector._refresh is not None:
                await asyncio.wait([collector._refresh])

    await visitors(18)
    assert len(asked) == 1
    assert collector._refresh is not None and collector._refresh.exception() is None  # rien d'échappé de la tâche
    await visitors(18.25)  # moins de 30 s après l'échec
    assert len(asked) == 1
    await visitors(19)
    assert len(asked) == 2


async def test_tiles_ahead_of_the_run_do_not_multiply_the_retries_either(tmp_path: Path) -> None:
    asked: list[int] = []
    down = [False]

    def portal(request: httpx.Request) -> httpx.Response:
        if down[0]:
            asked.append(1)
            return httpx.Response(502)
        return httpx.Response(200, content=GRIB) if request.url.params["coverageid"] == piaf_coverage_id(RUN) else httpx.Response(404)

    clock = [(RUN + timedelta(minutes=12)).timestamp()]
    collector = piaf(tmp_path, portal, clock)
    assert await collector.ensure_run() is not None
    down[0] = True
    clock[0] = (RUN + timedelta(minutes=18)).timestamp()
    ahead = int((RUN + timedelta(minutes=70)).timestamp())  # après la dernière échéance du run en mémoire
    for k in range(15):  # une pluie servie de la mémoire entre deux tuiles remet le disjoncteur à zéro
        await collector.get_rain_nowcast(43.0 + k / 100, 1.0, now=datetime.fromtimestamp(clock[0], tz=UTC))
        if collector._refresh is not None:
            await asyncio.wait([collector._refresh])
        run = await collector.ensure_run(required_epoch=ahead)
        assert run is not None and run.run == RUN
    assert len(asked) == 1


async def test_a_failed_step_stops_the_other_steps_of_the_run(tmp_path: Path) -> None:
    asked: list[int] = []

    async def portal(request: httpx.Request) -> httpx.Response:
        if request.url.params["coverageid"] != piaf_coverage_id(RUN):
            return httpx.Response(404)
        step = int(request.url.params["subset"][5:-1]) // 300
        asked.append(step)
        if step == 2:
            return httpx.Response(502)
        await asyncio.sleep(0.01)
        return httpx.Response(200, content=GRIB)

    clock = [(RUN + timedelta(minutes=12)).timestamp()]
    collector = piaf(tmp_path, portal, clock)
    with pytest.raises(httpx.HTTPStatusError):
        await collector._load({}, datetime.fromtimestamp(clock[0], tz=UTC), seen=None)
    at_failure = len(asked)
    await asyncio.sleep(0.3)
    assert len(asked) == at_failure < 12


# ------------------------------------------------------------------------------------------------ les tâches de fond


def background(name: str, tmp_path: Path) -> object:
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(404)))
    cfg = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="essai")  # type: ignore[call-arg]
    if name == "aromepi":
        return AromePiCollector(client, AromePiStore(tmp_path / name), cfg)
    if name == "aromeom":
        return AromeOmCollector(client, aromeom_module.AromeOmStore(tmp_path / name), cfg)
    if name == "ensemble":
        return PeAromeCollector(client, ProbabilityStore(tmp_path / name), cfg)
    if name == "opera":
        return OperaCollector(client, RadarStore(tmp_path / name, 3600, area=EUROPE), cfg)
    return RadarCollector(client, RadarStore(tmp_path / name, 3600), cfg)


@pytest.mark.parametrize("name", ["radar", "opera", "aromepi", "aromeom", "ensemble"])
async def test_a_disk_error_before_the_read_does_not_end_the_background_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    collector = background(name, tmp_path)
    turns, waits = [], []

    def full() -> list[int]:
        turns.append(1)
        raise OSError(28, "No space left on device")

    async def sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 3:
            raise asyncio.CancelledError

    assert collector.enabled()  # type: ignore[attr-defined]
    monkeypatch.setattr(collector.store, "epochs", full)  # type: ignore[attr-defined]
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await collector.run_forever()  # type: ignore[attr-defined]
    assert len(turns) == 3 and waits == [60, 60, 60]
    assert "No space" in (collector.last_error or "")  # type: ignore[attr-defined]


@pytest.mark.parametrize("name", ["aromepi", "ensemble"])
async def test_the_wait_after_a_long_failed_read_starts_when_it_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    collector = background(name, tmp_path)
    elapsed = [0.0]
    real = time.monotonic

    async def slow_failure(now: float) -> bool:
        elapsed[0] += 600.0
        raise httpx.ReadTimeout("trop long")

    monkeypatch.setattr(collector, "_fetch_new", slow_failure)
    monkeypatch.setattr(time, "monotonic", lambda: real() + elapsed[0])
    now = RUN.timestamp() + 5 * 3600
    assert collector.due(now)  # type: ignore[attr-defined]
    assert await collector.refresh(now) is False  # type: ignore[attr-defined]
    assert not collector.due(now + 600 + 60)  # type: ignore[attr-defined]  # une minute après la fin de la lecture
    assert collector.due(now + 600 + 185)  # type: ignore[attr-defined]


# ------------------------------------------------------------------------------------------------ une image en retard sur son annonce


async def test_a_file_older_than_announced_does_not_rewrite_the_kept_image(tmp_path: Path) -> None:
    announced = ["2026-11-18T08:25:00Z"]
    file = [("20261118", "082500")]

    def portal(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/produit"):
            return httpx.Response(200, content=make_h5(end=file[0]))
        return httpx.Response(200, json=test_radar.doc(announced[0]))

    collector = test_radar.make_collector(tmp_path, portal)
    drawn: list[int] = []
    collector.on_new_frame = lambda frame, stamp: drawn.append(frame.epoch)
    first = test_radar.EPOCH
    assert await collector.refresh(now=first + 150) is True
    stamp = collector.store.stamp(first)
    announced[0] = "2026-11-18T08:30:00Z"  # l'annonce avance, le fichier pas encore
    assert await collector.refresh(now=first + FIRST_TRY_AFTER_S + 1) is False
    assert collector.store.stamp(first) == stamp and drawn == [first]
    file[0] = ("20261118", "083000")
    assert await collector.refresh(now=first + FIRST_TRY_AFTER_S + 61) is True
    assert collector.store.epochs() == [first, first + 300] and drawn == [first, first + 300]
