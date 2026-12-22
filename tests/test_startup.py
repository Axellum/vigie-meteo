"""Le démarrage comme en production : uvicorn charge `create_app()` sans argument, les réglages viennent de l'environnement."""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app


def test_the_app_starts_without_settings_as_uvicorn_loads_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Le 22/12/2026, une ligne du démarrage lisait l'argument `settings`, vide en production : tous les tests le donnaient, et
    l'application ne démarrait plus. Ici, toutes les zones et tous les collecteurs par défaut, sans réseau (client simulé)."""
    monkeypatch.setenv("METEO_DB_PATH", str(tmp_path / "cache.db"))
    get_settings.cache_clear()
    try:
        app = create_app(http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(404))))
        with TestClient(app) as client:
            assert client.get("/v1/health").status_code == 200
            assert app.state.settings.db_path == str(tmp_path / "cache.db")
            assert set(app.state.radar_nowcasts) == {"antilles"}
    finally:
        get_settings.cache_clear()
