"""Un portail qui ne publie plus et une base occupée : pas de pluie passée dite fraîche, pas de lecture de fond qui s'arrête (sans réseau)."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest

from app.cache import CacheStore
from app.collectors import forests as forests_module
from app.collectors import meteofrance as meteofrance_module
from app.collectors.forests import ForestsCollector
from app.collectors.meteofrance import MeteoFranceNowcastCollector, piaf_coverage_id
from app.config import Settings
from tests.piaf_grib import encode

GRIB = encode(np.zeros((4, 4), dtype=np.float64), la1=45.0, lo1=0.0, step=1.0, north_to_south=True)
RUN = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)


async def test_a_portal_that_stopped_publishing_does_not_give_yesterdays_rain(tmp_path: Path) -> None:
    published = {piaf_coverage_id(RUN)}

    def portal(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=GRIB) if request.url.params["coverageid"] in published else httpx.Response(404)

    clock = [(RUN + timedelta(minutes=12)).timestamp()]
    cfg = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="essai", METEO_PIAF_STEPS=12)
    collector = MeteoFranceNowcastCollector(
        httpx.AsyncClient(transport=httpx.MockTransport(portal)), CacheStore(cfg.db_path), cfg, clock=lambda: clock[0]
    )

    def now() -> datetime:
        return datetime.fromtimestamp(clock[0], tz=UTC)

    assert (await collector.ensure_run()).run == RUN
    block, status = await collector.get_rain_nowcast(44.0, 1.0, now=now())
    assert status.status == "fresh" and block.slices[-1].time == RUN + timedelta(minutes=60)

    served = []
    for minutes in range(20, 26 * 60, 5):  # le portail répond 404 à tout, pendant un jour
        clock[0] = (RUN + timedelta(minutes=minutes)).timestamp()
        await collector.poll_once()
        if await collector.ensure_run() is not None:
            served.append(minutes)
    assert max(served) == 60  # jusqu'à sa dernière échéance, pas au-delà

    for lat in (44.0, 44.5):  # un point déjà lu au début (sa réponse est encore dans le cache), un point neuf
        block, status = await collector.get_rain_nowcast(lat, 1.0, now=now())
        assert status.status == "unavailable" and block.slices == []
    assert not collector._cache.is_circuit_open(collector.provider_name)  # le portail répond : le run suivant est pris aussitôt

    newer = datetime.fromtimestamp(clock[0] // 300 * 300, tz=UTC)
    published.add(piaf_coverage_id(newer))
    clock[0] += 600
    await collector.poll_once()
    assert (await collector.ensure_run()).run == newer


@pytest.mark.parametrize("source", ["piaf", "forests"])
async def test_a_background_read_survives_a_busy_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    cfg = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="essai")
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(404)))
    turns, waits = [], []

    async def busy(*_: object) -> None:
        turns.append(1)
        raise sqlite3.OperationalError("database is locked")

    async def sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 3:
            raise asyncio.CancelledError

    if source == "piaf":
        collector = MeteoFranceNowcastCollector(client, CacheStore(cfg.db_path), cfg)
        monkeypatch.setattr(collector, "poll_once", busy)
        monkeypatch.setattr(meteofrance_module.asyncio, "sleep", sleep)
    else:
        collector = ForestsCollector(client, CacheStore(cfg.db_path), cfg)
        monkeypatch.setattr(collector, "check", busy)
        monkeypatch.setattr(forests_module.asyncio, "sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await collector.run_forever()
    assert len(turns) == 3 and max(waits) <= 900  # trois tours malgré trois erreurs, et un nouvel essai avant un quart d'heure
    if source == "piaf":  # compté : une erreur qui dure ouvre le disjoncteur au lieu de redemander toutes les 15 s
        assert collector._cache.is_circuit_open(collector.provider_name)
    else:
        assert "locked" in (collector.last_error or "")
