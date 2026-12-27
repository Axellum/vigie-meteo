"""Une carte d'un autre run (restée de la veille dans un cache de la source) n'est jamais rangée sous le run demandé (sans réseau)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest

from app.collectors import aromepi, ensemble
from app.collectors.aromepi import AromePiCollector, AromePiStore
from app.collectors.ensemble import PeAromeCollector, PeArpegeCollector, ProbabilityStore
from app.collectors.grib2 import check_run
from app.config import Settings
from tests.grib_fields import field_message
from tests.piaf_grib import dated, encode

RUN = datetime(2026, 11, 18, 9, tzinfo=UTC)
MESSAGE = encode(np.zeros((8, 8)), la1=51.5, lo1=354.0, step=1.0)


def test_the_date_written_in_a_map_must_be_the_run_asked() -> None:
    check_run(dated(MESSAGE, RUN), RUN)
    for other in (RUN - timedelta(days=1), RUN - timedelta(hours=1), RUN + timedelta(minutes=15)):
        with pytest.raises(ValueError, match="reçue pour celui de 2026-11-18 09:00 UTC"):
            check_run(dated(MESSAGE, other), RUN)
    check_run(MESSAGE, RUN)  # aucune date écrite : rien ne prouve que la carte est d'un autre run
    check_run(b"GRIB", RUN)  # tronqué : le décodeur le dira


def test_the_date_is_read_where_the_decoder_of_the_overseas_files_reads_it() -> None:
    """`field_message` est l'autre fabrique, celle qui suit les fichiers relevés de l'outre-mer : la date y est au même endroit."""
    message = field_message(np.zeros((4, 4)), (0, 0, 0, 103, 2), RUN, 3, 10.0, 300.0)
    check_run(message, RUN)
    with pytest.raises(ValueError, match="carte du run"):
        check_run(message, RUN + timedelta(days=1))


def _aromepi(path: Path, client: httpx.AsyncClient, cfg: Settings) -> AromePiCollector:
    cfg.aromepi_requests_per_minute = 60_000
    return AromePiCollector(client, AromePiStore(path), cfg)


def _pearome(path: Path, client: httpx.AsyncClient, cfg: Settings) -> PeAromeCollector:
    cfg.pearome_requests_per_minute = 60_000
    return PeAromeCollector(client, ProbabilityStore(path), cfg)


def _pearp(path: Path, client: httpx.AsyncClient, cfg: Settings) -> PeArpegeCollector:
    cfg.pearp_requests_per_minute = 60_000
    return PeArpegeCollector(client, ProbabilityStore(path), cfg)


@pytest.mark.parametrize(
    ("make", "now"),
    [
        (_aromepi, datetime(2026, 11, 18, 9, 25, tzinfo=UTC)),  # run de 09 h
        (_pearome, datetime(2026, 11, 18, 11, 5, tzinfo=UTC)),  # run de 09 h
        (_pearp, datetime(2026, 11, 18, 9, 5, tzinfo=UTC)),  # run de 06 h
    ],
    ids=["aromepi", "pearome", "pearp"],
)
async def test_yesterdays_maps_are_not_stored_as_todays_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make: Callable, now: datetime
) -> None:  # type: ignore[type-arg]
    async def no_wait(_seconds: float) -> None: ...

    monkeypatch.setattr(aromepi.asyncio, "sleep", no_wait)
    run = now.replace(hour=6 if make is _pearp else 9, minute=0)
    written = [run - timedelta(days=1)]
    asked: list[str] = []

    def portal(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return httpx.Response(200, content=dated(MESSAGE, written[0]))

    cfg = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="essai")  # type: ignore[call-arg]
    async with httpx.AsyncClient(transport=httpx.MockTransport(portal)) as client:
        collector = make(tmp_path / "runs", client, cfg)
        assert await collector.refresh(now.timestamp()) is False
        assert "carte du run 2026-11-17" in (collector.last_error or "")
        assert collector.store.latest() is None
        assert len(asked) == len(set(asked))  # la même carte n'est pas redemandée aussitôt
        written[0] = run
        assert await collector.refresh(now.timestamp() + ensemble.RETRY_EVERY_S + 60) is True
        kept = collector.store.latest()
        assert kept is not None and kept.run == run
