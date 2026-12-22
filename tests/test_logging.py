"""`METEO_LOG_LEVEL` : le journal de la passerelle est écrit, une seule fois, au niveau demandé."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from app.main import configure_logging


@pytest.fixture
def app_logger() -> Iterator[logging.Logger]:
    logger = logging.getLogger("app")
    level, handlers = logger.level, logger.handlers[:]
    logger.handlers.clear()
    yield logger
    logger.setLevel(level)
    logger.handlers[:] = handlers


@pytest.mark.parametrize(("level", "written"), [("INFO", True), ("debug", True), ("WARNING", False), ("inconnu", True)])
def test_the_level_decides_what_is_written(
    app_logger: logging.Logger, capsys: pytest.CaptureFixture[str], level: str, written: bool
) -> None:
    configure_logging(level)
    configure_logging(level)  # deux démarrages dans un processus : pas deux lignes
    logging.getLogger("app.tile_store").info("tuiles piaf")
    assert capsys.readouterr().err.count("tuiles piaf") == int(written)
