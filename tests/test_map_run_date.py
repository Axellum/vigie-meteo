"""Une carte d'un autre run (restée de la veille dans un cache de la source) n'est jamais rangée sous le run demandé (sans réseau)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest

from app.collectors import aromepi
from app.collectors.aromepi import AromePiCollector, AromePiStore
from app.collectors.grib2 import check_run
from app.config import Settings
from tests.grib_fields import field_message
from tests.piaf_grib import dated, encode

RUN = datetime(2026, 11, 18, 9, tzinfo=UTC)
# Les 61 premiers octets d'une vraie carte du portail : rafales AROME-PI, run demandé 2026-12-27T13.00.00Z, échéance +1 h.
REAL = bytes.fromhex(
    "47524942ffff0002000000000027b7fd0000001501005500000f000107ea0c1b0d00000001000000480300001a7a210000000006ffffffffffffffffff"
)
MESSAGE = encode(np.zeros((8, 8)), la1=51.5, lo1=354.0, step=1.0)


def test_the_date_written_in_a_map_must_be_the_run_asked() -> None:
    check_run(dated(MESSAGE, RUN), RUN)
    for other in (RUN - timedelta(days=1), RUN - timedelta(hours=1), RUN + timedelta(minutes=15)):
        with pytest.raises(ValueError, match="reçue pour celui de 2026-11-18 09:00 UTC"):
            check_run(dated(MESSAGE, other), RUN)
    check_run(MESSAGE, RUN)  # aucune date écrite : rien ne prouve que la carte est d'un autre run
    check_run(b"GRIB", RUN)  # tronqué : le décodeur le dira


def test_a_real_map_of_the_portal_holds_the_run_asked() -> None:
    run = datetime(2026, 12, 27, 13, tzinfo=UTC)
    check_run(REAL, run)
    with pytest.raises(ValueError, match="carte du run 2026-12-27 13:00 UTC"):
        check_run(REAL, run + timedelta(hours=1))


def test_the_date_is_read_where_the_decoder_of_the_overseas_files_reads_it() -> None:
    """`field_message` est l'autre fabrique, celle qui suit les fichiers relevés de l'outre-mer : la date y est au même endroit."""
    message = field_message(np.zeros((4, 4)), (0, 0, 0, 103, 2), RUN, 3, 10.0, 300.0)
    check_run(message, RUN)
    with pytest.raises(ValueError, match="carte du run"):
        check_run(message, RUN + timedelta(days=1))


async def test_yesterdays_maps_are_not_stored_as_todays_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_wait(_seconds: float) -> None: ...

    monkeypatch.setattr(aromepi.asyncio, "sleep", no_wait)
    now = RUN + timedelta(minutes=25)
    written = [RUN - timedelta(days=1)]
    asked: list[str] = []

    def portal(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return httpx.Response(200, content=dated(MESSAGE, written[0]))

    cfg = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="essai")  # type: ignore[call-arg]
    cfg.aromepi_requests_per_minute = 60_000
    async with httpx.AsyncClient(transport=httpx.MockTransport(portal)) as client:
        collector = AromePiCollector(client, AromePiStore(tmp_path / "runs"), cfg)
        assert await collector.refresh(now.timestamp()) is False
        assert "carte du run 2026-11-17" in (collector.last_error or "")
        assert collector.store.latest() is None
        assert len(asked) == len(set(asked))  # la même carte n'est pas redemandée aussitôt
        written[0] = RUN
        assert await collector.refresh(now.timestamp() + 3600 / 4) is True
        kept = collector.store.latest()
        assert kept is not None and kept.run == RUN
