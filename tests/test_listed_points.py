"""Temps actuel sans valeur AROME, disjoncteur PIAF sous le trafic, carte des feux illisible (sans réseau)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.cache import CacheStore
from app.collectors.forests import KEY as FORESTS_KEY
from app.collectors.meteofrance import MeteoFranceNowcastCollector, piaf_coverage_id
from app.collectors.open_meteo import AROME_HD_MODEL, ARPEGE_EUROPE_MODEL, OpenMeteoCollector
from app.config import Settings
from app.main import create_app
from tests.piaf_grib import encode

RUN = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
GRIB = encode(np.zeros((4, 4), dtype=np.float64), la1=45.0, lo1=0.0, step=1.0, north_to_south=True)


def test_the_current_weather_takes_arpege_where_arome_is_null() -> None:
    current = {
        "time": "2026-12-27T10:00",
        f"temperature_2m_{AROME_HD_MODEL}": None,
        f"temperature_2m_{ARPEGE_EUROPE_MODEL}": 4.5,
        f"precipitation_{AROME_HD_MODEL}": 0.0,
        f"precipitation_{ARPEGE_EUROPE_MODEL}": 2.0,
        f"cloud_cover_{AROME_HD_MODEL}": None,
        f"cloud_cover_{ARPEGE_EUROPE_MODEL}": None,
        f"is_day_{AROME_HD_MODEL}": 0,
        f"is_day_{ARPEGE_EUROPE_MODEL}": 1,
    }
    got = OpenMeteoCollector.parse_current({"current": current})
    assert got is not None
    assert (got.temperature_c, got.source_model) == (4.5, ARPEGE_EUROPE_MODEL)
    assert (got.precipitation_mm, got.is_day, got.cloud_cover_pct) == (0.0, False, None)  # zéro est une valeur, l'absence reste nulle
    current[f"temperature_2m_{AROME_HD_MODEL}"] = 0.0
    got = OpenMeteoCollector.parse_current({"current": current})
    assert got is not None and (got.temperature_c, got.source_model) == (0.0, AROME_HD_MODEL)


# ------------------------------------------------------------------------------------------------ le disjoncteur PIAF


class Piaf:
    """Un collecteur PIAF, son horloge et un portail qu'on coupe."""

    def __init__(self, tmp_path: Path) -> None:
        self.minutes, self.down, self.asked = 12.0, False, 0
        self.published = {piaf_coverage_id(RUN)}
        cfg = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="essai", METEO_PIAF_STEPS=12)  # type: ignore[call-arg]
        self.cache = CacheStore(cfg.db_path, clock=lambda: self.now().timestamp())
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.portal))
        self.collector = MeteoFranceNowcastCollector(client, self.cache, cfg, clock=lambda: self.now().timestamp())

    def now(self) -> datetime:
        return RUN + timedelta(minutes=self.minutes)

    def portal(self, request: httpx.Request) -> httpx.Response:
        self.asked += 1
        if self.down:
            return httpx.Response(502)
        return httpx.Response(200, content=GRIB) if request.url.params["coverageid"] in self.published else httpx.Response(404)

    async def rain(self, k: int) -> tuple[str, int]:
        block, _ = await self.collector.get_rain_nowcast(42.0 + k / 100, 1.0, now=self.now())
        if self.collector._refresh is not None:
            await asyncio.wait([self.collector._refresh])
        return block.status, len(block.slices)

    @property
    def open(self) -> bool:
        return self.cache.is_circuit_open(self.collector.provider_name)


async def test_the_breaker_opens_under_traffic_and_the_rain_in_memory_is_still_given(tmp_path: Path) -> None:
    piaf = Piaf(tmp_path)
    assert await piaf.collector.poll_once()
    piaf.down = True
    piaf.minutes = 18
    for k in range(3):  # entre deux échecs du fond, un visiteur est servi de la mémoire
        assert await piaf.rain(k) == ("fresh", 12)
        await piaf.collector.poll_once()
        piaf.minutes += 0.25
    assert piaf.open
    asked = piaf.asked
    for k in range(10, 20):
        block, status = await piaf.collector.get_rain_nowcast(42.0 + k / 100, 1.0, now=piaf.now())
        assert (block.status, len(block.slices)) == ("stale", 12)  # points jamais demandés : la carte lue sert encore
        assert status.circuit_open and status.last_error and status.updated_at == RUN + timedelta(minutes=12)
        assert piaf.cache.get_cache(f"mf:piaf:{42.0 + k / 100}:1.0") is None  # pas rangée comme une réponse neuve
    assert piaf.asked == asked
    piaf.down = False
    piaf.published.add(piaf_coverage_id(RUN + timedelta(minutes=10)))
    piaf.minutes = 22  # la pause de deux minutes est finie
    assert await piaf.collector.poll_once()
    assert not piaf.open and piaf.cache.get_provider_state(piaf.collector.provider_name)["last_error"] is None


async def test_an_open_breaker_never_gives_a_map_too_old(tmp_path: Path) -> None:
    piaf = Piaf(tmp_path)
    assert await piaf.collector.poll_once()
    piaf.minutes = 28  # la carte a 16 minutes, la limite est de 15
    piaf.cache.record_failure(piaf.collector.provider_name, "panne", 1, 120)
    assert await piaf.rain(0) == ("unavailable", 0)


async def test_the_map_on_disk_is_given_after_a_restart_with_the_breaker_open(tmp_path: Path) -> None:
    piaf = Piaf(tmp_path)
    assert await piaf.collector.poll_once()
    piaf.cache.record_failure(piaf.collector.provider_name, "panne", 1, 120)
    piaf.minutes = 13
    again = Piaf(tmp_path)
    again.minutes = 13
    store, loads = again.collector._store, []
    assert store is not None
    load = store.load
    store.load = lambda *args: loads.append(args) or load(*args)  # type: ignore[method-assign,func-returns-value]
    assert await asyncio.gather(*(again.rain(k) for k in range(20))) == [("stale", 12)] * 20
    assert len(loads) == 1 and again.asked == 0  # vingt visites ensemble : une seule lecture de la carte


async def test_the_frames_asked_together_read_the_disk_once(tmp_path: Path) -> None:
    assert await Piaf(tmp_path).collector.poll_once()
    again = Piaf(tmp_path)
    store, loads = again.collector._store, []
    assert store is not None
    load = store.load
    store.load = lambda *args: loads.append(args) or load(*args)  # type: ignore[method-assign,func-returns-value]
    runs = await asyncio.gather(*(again.collector.ensure_run(again.now()) for _ in range(20)))
    assert [r.run for r in runs if r is not None] == [RUN] * 20 and len(loads) == 1


async def test_visits_never_prolong_the_pause_of_an_unreadable_map(tmp_path: Path) -> None:
    piaf = Piaf(tmp_path)
    assert await piaf.collector.poll_once()
    for step in piaf.collector.current_run().steps:  # type: ignore[union-attr]
        step.values[:] = np.nan
    for k in range(3):
        assert await piaf.rain(k) == ("unavailable", 0)
    assert piaf.open  # toute la carte est illisible : c'est une panne
    piaf.minutes += 1.5
    assert await piaf.rain(5) == ("unavailable", 0)
    piaf.minutes += 0.6  # deux minutes après l'ouverture, pas après la dernière visite
    assert not piaf.open


async def test_a_run_read_after_a_visit_clears_the_failures(tmp_path: Path) -> None:
    piaf = Piaf(tmp_path)
    assert await piaf.collector.poll_once()
    piaf.cache.record_failure(piaf.collector.provider_name, "panne", 3, 120)
    piaf.published.add(piaf_coverage_id(RUN + timedelta(minutes=5)))
    piaf.minutes = 18
    await piaf.rain(0)
    assert piaf.collector.current_run().run == RUN + timedelta(minutes=5)  # type: ignore[union-attr]
    assert piaf.cache.get_provider_state(piaf.collector.provider_name)["last_error"] is None


async def test_a_point_without_a_value_does_not_open_the_breaker_for_everybody(tmp_path: Path) -> None:
    piaf = Piaf(tmp_path)
    assert await piaf.collector.poll_once()
    for step in piaf.collector.current_run().steps:  # type: ignore[union-attr]
        step.values[0, :] = np.nan
        step.values[-1, :] = np.nan
    for k in range(5):
        block, status = await piaf.collector.get_rain_nowcast(45.0 - k / 100, 1.0, now=piaf.now())
        assert (block.status, block.slices) == ("unavailable", []) and "illisible" in (status.last_error or "")
    assert not piaf.open and piaf.cache.get_provider_state(piaf.collector.provider_name)["last_error"] is None


# ------------------------------------------------------------------------------------------------ la carte des feux

GOOD = "reference_time;dep_code;niveau_j1;niveau_j2;dep_nom\n2026-07-01T14:50:05Z;11;2;1;Aude\n"
RENAMED = "reference_time;dep_code;danger_j1;danger_j2;dep_nom\n2026-07-02T14:50:05Z;11;4;4;Aude\n"
OTHER = "<html>nouveau format</html>"


@pytest.fixture
def forests(tmp_path: Path):  # type: ignore[no-untyped-def]
    answer: list[httpx.Response] = []
    cfg = Settings(METEOFRANCE_API_KEY="essai", METEO_API_KEY=None, METEO_DB_PATH=str(tmp_path / "c.db"))  # type: ignore[call-arg]
    app = create_app(cfg, httpx.AsyncClient(transport=httpx.MockTransport(lambda _: answer[0])))
    with TestClient(app) as api:

        def check(response: httpx.Response) -> httpx.Response:
            answer[:] = [response]
            asyncio.run(app.state.forests.check())
            return api.get("/v1/forests")

        yield check, app


@pytest.mark.parametrize("text", [RENAMED, RENAMED.replace("dep_code", "departement")])
def test_a_fire_map_that_cannot_be_read_never_says_out_of_season(forests: tuple[Callable, object], text: str) -> None:
    check, app = forests
    assert check(httpx.Response(404)).json()["status"] == "out_of_season"
    assert check(httpx.Response(502)).json()["status"] == "out_of_season"  # une panne ne dément rien
    assert check(httpx.Response(200, text=text)).status_code == 503
    assert "lisible" in app.state.forests.last_error  # type: ignore[attr-defined]


@pytest.mark.parametrize("text", ["", OTHER, "<!DOCTYPE html>\n<p>a, b, c</p>\n<p>d, e, f</p>", GOOD.splitlines()[0]])
def test_an_answer_that_is_not_a_published_table_leaves_out_of_season(forests: tuple[Callable, object], text: str) -> None:
    check, app = forests
    check(httpx.Response(404))
    assert check(httpx.Response(200, text=text)).json()["status"] == "out_of_season"
    assert "lisible" in app.state.forests.last_error  # type: ignore[attr-defined]


@pytest.mark.parametrize("text", [RENAMED, OTHER])
def test_the_last_readable_fire_map_stays_twelve_hours_then_goes(forests: tuple[Callable, object], text: str) -> None:
    check, app = forests
    good = check(httpx.Response(200, text=GOOD)).json()
    assert good["departments"][0]["level_d1"] == 2
    assert check(httpx.Response(200, text=text)).json() == good  # avec la date de sa dernière lecture
    cache: CacheStore = app.state.cache  # type: ignore[attr-defined]
    cache._conn.execute("UPDATE cache_entries SET updated_at_ts = updated_at_ts - 13 * 3600 WHERE cache_key = ?", (FORESTS_KEY,))
    cache._conn.commit()
    assert check(httpx.Response(200, text=text)).status_code == 503
