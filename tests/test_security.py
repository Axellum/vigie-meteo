"""Regression tests for optional API key authentication (`METEO_API_KEY`)."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.security import PUBLIC_PATHS


def _sample_open_meteo_payload() -> dict[str, Any]:
    return {
        "latitude": 48.86,
        "longitude": 2.34,
        "current": {
            "time": "2026-11-15T10:00",
            "temperature_2m_meteofrance_arome_france_hd": 12.4,
            "apparent_temperature_meteofrance_arome_france_hd": 10.8,
            "relative_humidity_2m_meteofrance_arome_france_hd": 78,
            "precipitation_meteofrance_arome_france_hd": 0.0,
            "wind_speed_10m_meteofrance_arome_france_hd": 14.2,
            "wind_gusts_10m_meteofrance_arome_france_hd": 26.0,
            "wind_direction_10m_meteofrance_arome_france_hd": 240,
            "surface_pressure_meteofrance_arome_france_hd": 1018.5,
            "cloud_cover_meteofrance_arome_france_hd": 45,
            "weather_code_meteofrance_arome_france_hd": 2,
            "is_day_meteofrance_arome_france_hd": 1,
        },
        "hourly": {
            "time": ["2026-11-15T10:00", "2026-11-15T11:00"],
            "temperature_2m_meteofrance_arome_france_hd": [12.4, 13.1],
            "temperature_2m_meteofrance_arpege_europe": [12.0, 12.9],
            "precipitation_meteofrance_arome_france_hd": [0.0, 0.2],
            "precipitation_meteofrance_arpege_europe": [0.0, 0.1],
            "wind_speed_10m_meteofrance_arome_france_hd": [14.2, 15.0],
            "wind_speed_10m_meteofrance_arpege_europe": [13.0, 14.0],
            "weather_code_meteofrance_arome_france_hd": [2, 61],
            "weather_code_meteofrance_arpege_europe": [2, 61],
        },
        "daily": {
            "time": ["2026-11-15"],
            "temperature_2m_min_meteofrance_arpege_europe": [8.1],
            "temperature_2m_max_meteofrance_arpege_europe": [14.6],
            "precipitation_sum_meteofrance_arpege_europe": [1.2],
            "wind_speed_10m_max_meteofrance_arpege_europe": [18.5],
            "wind_gusts_10m_max_meteofrance_arpege_europe": [35.0],
            "uv_index_max_meteofrance_arpege_europe": [2.1],
            "weather_code_meteofrance_arpege_europe": [61],
            "sunrise_meteofrance_arpege_europe": ["2026-11-15T07:01"],
            "sunset_meteofrance_arpege_europe": ["2026-11-15T16:12"],
        },
    }


def _make_client(tmp_path: Path, api_key: str | None) -> TestClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "open-meteo.local":
            return httpx.Response(200, json=_sample_open_meteo_payload())
        return httpx.Response(404, json={"detail": "not mocked"})

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = Settings(
        METEO_DB_PATH=str(tmp_path / "security_test.db"),
        METEO_API_KEY=api_key,
        METEOFRANCE_API_KEY=None,
        OPEN_METEO_BASE_URL="http://open-meteo.local:8080",
        OPEN_METEO_FALLBACK_URL=None,
        METEO_RADAR_ENABLED=False,
        METEO_RADAR_WORLD_AREAS="",
        METEO_AROMEPI_ENABLED=False,
        METEO_PEAROME_ENABLED=False,
        METEO_PEARP_ENABLED=False,
        METEO_AROMEOM_ENABLED=False,
        METEO_FORESTS_ENABLED=False,
    )
    app = create_app(settings=settings, http_client=async_client)
    return TestClient(app)


@pytest.mark.parametrize("api_key", [None, "", "   \n"])
def test_opt_in_api_key_disabled_when_unset_empty_or_whitespace(tmp_path: Path, api_key: str | None) -> None:
    """When METEO_API_KEY is unset, empty, or whitespace-only, protected routes remain open."""
    with _make_client(tmp_path, api_key=api_key) as client:
        health = client.get("/v1/health")
        assert health.status_code == 200
        assert health.json()["api_key_required"] is False

        weather = client.get("/v1/weather", params={"lat": 48.85, "lon": 2.35})
        assert weather.status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": "super-secret-key"},
        {"Authorization": "Bearer super-secret-key"},
        {"Authorization": "bearer   super-secret-key  "},
    ],
)
def test_enforced_api_key_accepts_x_api_key_and_bearer(tmp_path: Path, headers: dict[str, str]) -> None:
    """When METEO_API_KEY is set, X-API-Key and case-insensitive Bearer tokens succeed."""
    with _make_client(tmp_path, api_key="super-secret-key") as client:
        resp = client.get("/v1/weather", params={"lat": 48.85, "lon": 2.35}, headers=headers)
        assert resp.status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-API-Key": "wrong-key"},
        {"Authorization": "Bearer wrong-key"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
    ],
)
def test_enforced_api_key_rejects_missing_or_invalid_credentials_with_rfc9457(
    tmp_path: Path,
    headers: dict[str, str],
) -> None:
    """Missing or invalid credentials return RFC 9457 401 problem+json with secret redaction on instance."""
    secret = "super-secret-key"
    with _make_client(tmp_path, api_key=secret) as client:
        resp = client.get(f"/v1/weather/{secret}", headers=headers)
        assert resp.status_code == 401
        assert resp.headers["content-type"].startswith("application/problem+json")
        problem = json.loads(resp.content)
        assert problem["status"] == 401
        assert problem["title"] == "Unauthorized"
        assert problem["type"] == "https://httpstatuses.com/401"
        assert secret not in problem["instance"]
        assert "***REDACTED***" in problem["instance"]


@pytest.mark.parametrize("path", sorted(PUBLIC_PATHS))
def test_public_paths_exempt_when_api_key_enforced(tmp_path: Path, path: str) -> None:
    """Public endpoints (/v1/health, /docs, /redoc, /openapi.json) never return 401."""
    with _make_client(tmp_path, api_key="super-secret-key") as client:
        resp = client.get(path)
        assert resp.status_code == 200


def test_options_preflight_exempt_when_api_key_enforced(tmp_path: Path) -> None:
    """OPTIONS preflight requests are exempt from API key enforcement."""
    with _make_client(tmp_path, api_key="super-secret-key") as client:
        resp = client.options("/v1/weather")
        assert resp.status_code != 401
