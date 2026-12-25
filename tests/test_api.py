"""Tests unitaires et d'intégration de l'API unifiée (sans réseau réel)."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, redact_secret
from app.main import create_app
from tests.piaf_grib import piaf_filled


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
            "time": [
                "2026-11-15T10:00",
                "2026-11-15T11:00",
                "2026-11-17T12:00",
            ],
            "temperature_2m_meteofrance_arome_france_hd": [12.4, 13.1, None],
            "temperature_2m_meteofrance_arpege_europe": [12.0, 12.9, 15.2],
            "precipitation_meteofrance_arome_france_hd": [0.0, 0.2, None],
            "precipitation_meteofrance_arpege_europe": [0.0, 0.1, 1.4],
            "wind_speed_10m_meteofrance_arome_france_hd": [14.2, 15.0, None],
            "wind_speed_10m_meteofrance_arpege_europe": [13.0, 14.0, 22.0],
            "weather_code_meteofrance_arome_france_hd": [2, 61, None],
            "weather_code_meteofrance_arpege_europe": [2, 61, 63],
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


def _piaf_step(request: httpx.Request) -> int:
    subsets = request.url.params.get_list("subset")
    time_subset = next(s for s in subsets if s.startswith("time("))
    return int(time_subset[5:-1])


def _piaf_response(request: httpx.Request) -> httpx.Response:
    """PIAF simulé (une carte GRIB2 de toute la France par échéance) : sec, sauf 0,3 mm en 5 min (3,6 mm/h, pluie
    modérée) partout aux échéances +10 min (déjà passée quand le run est lu, 10 à 15 min après son heure) et +30 min."""
    return httpx.Response(200, content=piaf_filled(0.3 if _piaf_step(request) in (600, 1800) else 0.0))


def _make_client(
    tmp_path: Path,
    handler,
    api_key: str | None = None,
    mf_key: str | None = "secret-mf-token-123",
    fail_threshold: int = 2,
    **settings_overrides: Any,
) -> TestClient:
    transport = httpx.MockTransport(handler)
    async_client = httpx.AsyncClient(transport=transport)
    settings = Settings(
        METEO_DB_PATH=str(tmp_path / "test_cache.db"),
        METEO_API_KEY=api_key,
        METEOFRANCE_API_KEY=mf_key,
        OPEN_METEO_BASE_URL="http://open-meteo.local:8080",
        OPEN_METEO_FALLBACK_URL=None,
        METEO_CIRCUIT_FAIL_THRESHOLD=fail_threshold,
        METEO_CIRCUIT_COOLDOWN_SECONDS=60,
        **settings_overrides,
    )
    app = create_app(settings=settings, http_client=async_client)
    return TestClient(app)


def test_unified_weather_merges_arome_arpege_and_meteofrance(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/v1/meteofrance" in url:
            return httpx.Response(200, json=_sample_open_meteo_payload())
        if "/pro/piaf/" in url:
            return _piaf_response(request)
        return httpx.Response(404)

    with _make_client(tmp_path, handler) as client:
        resp = client.get("/v1/weather", params={"lat": 48.8566, "lon": 2.3522})
        assert resp.status_code == 200
        data = resp.json()

        # Fusion AROME HD (0-48h) puis ARPEGE Europe (J+2)
        assert len(data["hourly"]) == 3
        assert data["hourly"][0]["source_model"] == "meteofrance_arome_france_hd"
        assert data["hourly"][0]["temperature_c"] == 12.4
        assert data["hourly"][2]["source_model"] == "meteofrance_arpege_europe"
        assert data["hourly"][2]["temperature_c"] == 15.2

        # Vigilances et observations : lues par Vigie elle-même, plus par la passerelle
        assert "vigilance" not in data and "observation" not in data
        assert set(data["sources"]) == {"forecast", "rain_nowcast"}

        # Pluie dans l'heure
        assert data["rain_nowcast"]["status"] == "fresh"
        assert data["rain_nowcast"]["source_model"] == "meteofrance-piaf"
        assert len(data["rain_nowcast"]["slices"]) == 12
        assert data["rain_nowcast"]["slices"][1]["rain_level"] == 3
        assert data["rain_nowcast"]["slices"][1]["rain_mm_h"] == 3.6


def test_stale_while_revalidate_and_circuit_breaker_on_502(tmp_path: Path) -> None:
    mf_should_fail = False

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/pro/piaf/" in url:
            if mf_should_fail:
                return httpx.Response(502, text="Bad Gateway secret-mf-token-123")
            return _piaf_response(request)
        return httpx.Response(404)

    with _make_client(tmp_path, handler) as client:
        # 1. Premier appel : PIAF frais, mis en cache
        r1 = client.get("/v1/rain-nowcast", params={"lat": 48.85, "lon": 2.35})
        assert r1.status_code == 200
        assert r1.json()["status"] == "fresh"

        # 2. Panne 502 de Météo-France et cache expiré (10 min > 5 min de TTL, < 24 h de max_stale)
        mf_should_fail = True
        import time

        client.app.state.cache._conn.execute(
            "UPDATE cache_entries SET updated_at_ts = ?",
            (time.time() - 600,),
        )
        client.app.state.cache._conn.commit()
        # La carte PIAF en mémoire a vieilli elle aussi (une heure : des runs plus récents existent) ; il faut la
        # recharger, et le WCS est en panne
        from datetime import timedelta

        piaf_run = client.app.state.now_collector._run
        piaf_run.loaded_at = time.time() - 3600
        piaf_run.run -= timedelta(hours=1)
        for stored in client.app.state.now_collector._store.directory.glob("*.npz"):
            stored.unlink()  # la copie sur disque (partagée avec l'autre processus) a vieilli avec celle de la mémoire

        r2 = client.get("/v1/rain-nowcast", params={"lat": 48.85, "lon": 2.35})
        assert r2.status_code == 200
        body = r2.json()
        assert body["status"] == "stale"
        assert body["source_model"] == "meteofrance-piaf"
        assert len(body["slices"]) == 12
        # Le secret Météo-France est masqué dans last_error
        health = client.get("/v1/health").json()
        assert "secret-mf-token-123" not in (health["sources"]["meteofrance-nowcast"]["last_error"] or "")


def test_compact_endpoint_under_4kb_for_esp32(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/v1/meteofrance" in url:
            return httpx.Response(200, json=_sample_open_meteo_payload())
        if "/pro/piaf/" in url:
            return _piaf_response(request)
        return httpx.Response(404)

    with _make_client(tmp_path, handler) as client:
        resp = client.get("/v1/compact", params={"lat": 48.85, "lon": 2.35})
        assert resp.status_code == 200
        raw_bytes = len(resp.content)
        assert raw_bytes < 4096
        data = resp.json()
        assert data["temp_c"] == 12.4
        assert "vig_lvl" not in data and "dept" not in data
        assert data["rain_1h_max"] == 3


def test_compact_next_hours_start_at_the_current_hour() -> None:
    from datetime import UTC, datetime, timedelta

    from app.models import HourlyForecastPoint
    from app.services.weather import hours_from_now

    midnight = datetime(2026, 11, 15, tzinfo=UTC)
    hourly = [HourlyForecastPoint(time=midnight + timedelta(hours=h), source_model="m") for h in range(48)]
    for now_h, minute in ((0, 0), (11, 59), (18, 22), (23, 59)):
        found = hours_from_now(hourly, midnight + timedelta(hours=now_h, minutes=minute))
        assert [h.time for h in found] == [midnight + timedelta(hours=now_h + k) for k in range(12)]
    assert hours_from_now(hourly, midnight + timedelta(hours=48)) == []  # une vieille prévision ne donne pas d'heure passée


def test_rain_within_the_hour_ignores_what_is_over_and_what_is_later() -> None:
    from datetime import UTC, datetime, timedelta

    from app.models import RainNowcastSlice
    from app.services.weather import rain_level_within_the_hour

    now = datetime(2026, 11, 15, 18, 22, tzinfo=UTC)
    run = datetime(2026, 11, 15, 18, 10, tzinfo=UTC)

    def level(step: int, count: int, wet_end: int) -> int | None:
        """Le niveau annoncé si seule la tranche qui finit `wet_end` minutes après le run est forte."""
        ends = [step * k for k in range(1, count + 1)]
        assert wet_end in ends
        slices = [RainNowcastSlice(time=run + timedelta(minutes=e), rain_level=4 if e == wet_end else 1) for e in ends]
        return rain_level_within_the_hour(slices, now)

    # PIAF : 18 tranches de 5 min, de 18 h 15 à 19 h 40
    assert [level(5, 18, end) for end in (10, 15, 70, 75, 80, 90)] == [1, 4, 4, 4, 1, 1]  # finie à 18 h 20 ; 19 h 20 à 25 compte ; pas 19 h 25 à 30
    # Le repli : 8 tranches de 15 min
    assert [level(15, 8, end) for end in (15, 75, 90, 120)] == [4, 4, 1, 1]
    old = [RainNowcastSlice(time=now - timedelta(minutes=m), rain_level=4) for m in (15, 10, 5, 0)]
    assert rain_level_within_the_hour(old, now) is None and rain_level_within_the_hour([], now) is None


def test_compact_route_does_not_announce_the_rain_of_the_next_hour_but_one(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "/pro/piaf/" in str(request.url):
            return httpx.Response(200, content=piaf_filled(1.0 if _piaf_step(request) == 5400 else 0.0))  # +90 min : dans 75 à 80 min
        return httpx.Response(200, json=_sample_open_meteo_payload())

    with _make_client(tmp_path, handler, METEO_PIAF_STEPS=18) as client:
        assert client.get("/v1/compact", params={"lat": 48.85, "lon": 2.35}).json()["rain_1h_max"] == 1


def test_compact_route_gives_only_hours_to_come(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    first = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=18)
    payload = _sample_open_meteo_payload()
    payload["hourly"] = {
        "time": [f"{first + timedelta(hours=h):%Y-%m-%dT%H:%M}" for h in range(48)],
        "temperature_2m_meteofrance_arome_france_hd": [float(h) for h in range(48)],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload) if "/v1/meteofrance" in str(request.url) else httpx.Response(404)

    with _make_client(tmp_path, handler, mf_key=None) as client:
        hours = client.get("/v1/compact", params={"lat": 48.85, "lon": 2.35}).json()["next_hours"]
    assert len(hours) == 12 and hours[0]["tc"] in (18.0, 19.0)  # 19 si l'heure a tourné pendant le test
    assert all(h["t"] > now.timestamp() - 3600 for h in hours)


@pytest.mark.parametrize(("offset_h", "day"), [(2, "2026-07-14"), (1, "2026-11-15")])
def test_the_daily_forecast_covers_the_french_day_and_the_times_stay_utc(tmp_path: Path, offset_h: int, day: str) -> None:
    """Un faux Open-Meteo : le jour demandé se compte dans le fuseau demandé, les heures sont écrites sans fuseau."""
    from datetime import UTC, datetime, timedelta

    midnight_utc = datetime.fromisoformat(day).replace(tzinfo=UTC)
    showers = midnight_utc - timedelta(minutes=30)  # 5 mm à 23 h 30 UTC la veille : 0 h 30 ou 1 h 30 en France, donc ce jour-là

    def handler(request: httpx.Request) -> httpx.Response:
        if "/v1/meteofrance" not in str(request.url) or "minutely_15" in str(request.url):
            return httpx.Response(404)
        zone = request.url.params["timezone"]
        offset = timedelta(hours={"UTC": 0, "Europe/Paris": offset_h}[zone])

        def local(utc: datetime) -> str:
            return f"{utc + offset:%Y-%m-%dT%H:%M}"

        start = midnight_utc - offset
        body = {
            "timezone": zone,
            "utc_offset_seconds": int(offset.total_seconds()),
            "current": {"time": local(midnight_utc + timedelta(hours=10)), "temperature_2m": 20.0},
            "hourly": {"time": [local(start + timedelta(hours=h)) for h in range(24)], "temperature_2m": [20.0] * 24},
            "daily": {
                "time": [day],
                "precipitation_sum": [5.0 if start <= showers else 0.0],
                "sunrise": [local(midnight_utc + timedelta(hours=5))],
                "sunset": [local(midnight_utc + timedelta(hours=19))],
            },
        }
        return httpx.Response(200, json=body)

    with _make_client(tmp_path, handler, mf_key=None) as client:
        answer = client.get("/v1/weather", params={"lat": 48.85, "lon": 2.35}).json()
    today = answer["daily"][0]
    assert (today["date"], today["precipitation_sum_mm"]) == (day, 5.0)
    assert (today["sunrise"], today["sunset"]) == (f"{day}T05:00:00Z", f"{day}T19:00:00Z")
    assert answer["current"]["time"] == f"{day}T10:00:00Z"
    first = datetime.fromisoformat(answer["hourly"][0]["time"])
    assert first == midnight_utc - timedelta(hours=offset_h)  # la série commence à minuit en France, en UTC


def test_vigilance_and_observation_routes_are_gone(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"aucun appel amont attendu : {request.url}")

    with _make_client(tmp_path, handler) as client:
        for path in ("/v1/vigilances", "/v1/vigilances/geojson", "/v1/observations?lat=48.85&lon=2.35"):
            assert client.get(path).status_code == 404, path
        assert set(client.get("/v1/health").json()["sources"]) == {
            "open-meteo",
            "meteofrance-nowcast",
            "meteofrance-radar",
            "meteofrance-radar-antilles",
            "meteofrance-radar-reunion",
            "meteofrance-radar-new-caledonia",
            "vigie-radar-nowcast-antilles",
            "opera-radar-europe",
            "eccc-radar-north-america",
            "meteofrance-aromepi",
            "meteofrance-aromeom",
            "meteofrance-dpclim",
            "meteofrance-forests",
            "meteofrance-pearome",
            "meteofrance-pearp",
        }


def test_api_key_auth_and_rfc9457_problem_json(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_sample_open_meteo_payload())

    with _make_client(tmp_path, handler, api_key="mon-secret-api") as client:
        # /v1/health reste public
        h = client.get("/v1/health")
        assert h.status_code == 200
        assert h.json()["api_key_required"] is True

        # Sans clé -> 401 RFC 9457
        r_unauth = client.get("/v1/weather", params={"lat": 48.85, "lon": 2.35})
        assert r_unauth.status_code == 401
        assert r_unauth.headers["content-type"].startswith("application/problem+json")
        problem = json.loads(r_unauth.content)
        assert problem["status"] == 401
        assert problem["title"] == "Unauthorized"

        # Avec X-API-Key -> 200
        r_ok = client.get(
            "/v1/weather",
            params={"lat": 48.85, "lon": 2.35},
            headers={"X-API-Key": "mon-secret-api"},
        )
        assert r_ok.status_code == 200


@pytest.mark.parametrize("bad_lat", [95.0, -91.0])
def test_validation_error_returns_rfc9457(tmp_path: Path, bad_lat: float) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    with _make_client(tmp_path, handler) as client:
        resp = client.get("/v1/weather", params={"lat": bad_lat, "lon": 2.35})
        assert resp.status_code == 422
        assert resp.headers["content-type"].startswith("application/problem+json")
        assert resp.json()["status"] == 422


def test_proxy_forecast_and_marine_endpoints(tmp_path: Path) -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "/v1/marine" in str(request.url):
            return httpx.Response(200, json={"current": {"wave_height": 0.94, "sea_surface_temperature": 16.6}})
        return httpx.Response(200, json=_sample_open_meteo_payload())

    with _make_client(tmp_path, handler) as client:
        r_fc = client.get("/v1/forecast", params={"latitude": 43.65, "longitude": -1.45, "current": "temperature_2m"})
        assert r_fc.status_code == 200
        assert any("/v1/meteofrance" in u for u in seen_urls)

        r_mar = client.get("/v1/marine", params={"latitude": 43.65, "longitude": -1.45, "current": "wave_height"})
        assert r_mar.status_code == 200
        assert r_mar.json()["current"]["wave_height"] == 0.94
        assert any("/v1/marine" in u for u in seen_urls)


def test_proxy_forecast_says_whether_the_answer_is_fresh_or_stale(tmp_path: Path) -> None:
    """Un client qui exige du frais (Vigie) doit pouvoir refuser une réponse servie depuis un cache périmé (avec le cache : 90 s)."""
    state = {"up": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if not state["up"]:
            return httpx.Response(503)
        return httpx.Response(200, json=_sample_open_meteo_payload())

    params = {"latitude": 47.66, "longitude": -2.76, "models": "meteofrance_seamless", "current": "temperature_2m"}
    with _make_client(tmp_path, handler, METEO_PROXY_FORECAST_TTL_SECONDS=90) as client:
        first = client.get("/v1/forecast", params=params)
        assert first.headers["x-cache-status"] == "fresh" and first.headers["x-cache-age"] == "0"
        assert first.json() == _sample_open_meteo_payload()  # the body is Open-Meteo's, unchanged

        # Open-Meteo goes down and the cached answer expires: the proxy still answers, and says so.
        state["up"] = False
        cache = client.app.state.cache
        with cache._lock:
            cache._conn.execute("UPDATE cache_entries SET updated_at_ts = updated_at_ts - 200")
            cache._conn.commit()
        stale = client.get("/v1/forecast", params=params)
        assert stale.status_code == 200 and stale.headers["x-cache-status"] == "stale"
        assert stale.json() == first.json()


def _sample_arome_15m_payload(first: int = 1) -> dict[str, Any]:
    """Quatre quarts d'heure qui se suivent ; le premier finit au `first`-ième quart d'heure rond à venir (0 : au dernier passé)."""
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    quarter = now.replace(minute=now.minute // 15 * 15, second=0, microsecond=0)
    return {
        "latitude": 43.65,
        "longitude": -1.45,
        "minutely_15": {
            "time": [f"{quarter + timedelta(minutes=15 * (first + k)):%Y-%m-%dT%H:%M}" for k in range(4)],
            "precipitation": [0.0, 0.25, 0.9, 2.0],
        },
    }


def test_rain_nowcast_falls_back_to_arome_15m_when_piaf_fails(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/pro/piaf/" in url:
            return httpx.Response(503)
        if "/v1/meteofrance" in url and "minutely_15" in url:
            return httpx.Response(200, json=_sample_arome_15m_payload())
        if "/v1/meteofrance" in url:
            return httpx.Response(200, json=_sample_open_meteo_payload())
        return httpx.Response(404)

    with _make_client(tmp_path, handler) as client:
        r_now = client.get("/v1/rain-nowcast", params={"lat": 43.65, "lon": -1.45})
        assert r_now.status_code == 200
        now_data = r_now.json()
        assert now_data["status"] == "fresh"
        assert now_data["source_model"] == "meteofrance_arome_france_hd_15min"
        assert [s["rain_level"] for s in now_data["slices"]] == [1, 2, 3, 4]
        assert now_data["slices"][1]["rain_mm_h"] == 1.0

        r_weather = client.get("/v1/weather", params={"lat": 43.65, "lon": -1.45})
        assert r_weather.status_code == 200
        w_data = r_weather.json()
        assert w_data["rain_nowcast"]["source_model"] == "meteofrance_arome_france_hd_15min"
        assert len(w_data["rain_nowcast"]["slices"]) == 4


@pytest.mark.parametrize(("first", "levels"), [(0, [2, 3, 4]), (-2, [4]), (-20, [])])
def test_the_arome_quarter_hours_already_over_are_not_given(tmp_path: Path, first: int, levels: list[int]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "minutely_15" in str(request.url):
            return httpx.Response(200, json=_sample_arome_15m_payload(first))
        return httpx.Response(200, json=_sample_open_meteo_payload())

    with _make_client(tmp_path, handler) as client:
        client.app.state.cache.record_failure("meteofrance-nowcast", "panne", 1, 3600)  # PIAF en panne
        block = client.get("/v1/rain-nowcast", params={"lat": 43.65, "lon": -1.45}).json()
    assert [s["rain_level"] for s in block["slices"]] == levels
    assert block["status"] == ("fresh" if levels else "unavailable")


def test_without_mf_key_uses_arome_15m_nowcast_and_reports_health(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/v1/meteofrance" in url and "minutely_15" in url:
            return httpx.Response(200, json=_sample_arome_15m_payload())
        if "/v1/meteofrance" in url:
            return httpx.Response(200, json=_sample_open_meteo_payload())
        return httpx.Response(404)

    with _make_client(tmp_path, handler, mf_key=None) as client:
        h = client.get("/v1/health")
        assert h.status_code == 200
        assert h.json()["sources"]["meteofrance-nowcast"]["status"] == "not_configured"

        now = client.get("/v1/rain-nowcast", params={"lat": 43.48, "lon": -1.52})
        assert now.status_code == 200
        assert now.json()["source_model"] == "meteofrance_arome_france_hd_15min"


def test_piaf_helpers_run_candidates_parse_and_levels() -> None:
    from datetime import UTC, datetime

    from app.collectors.meteofrance import (
        piaf_coverage_id,
        piaf_mm_5min,
        piaf_run_candidates,
        rain_slice_from_mm_5min,
    )

    now = datetime(2026, 11, 16, 20, 38, 12, tzinfo=UTC)
    runs = piaf_run_candidates(now, publish_delay_minutes=10)
    assert [r.strftime("%H:%M") for r in runs] == ["20:25", "20:20", "20:15"]
    assert piaf_coverage_id(runs[0]) == (
        "TOTAL_PRECIPITATION_RATE__GROUND_OR_WATER_SURFACE___2026-11-16T20.25.00Z_PT5M"
    )

    assert piaf_mm_5min(0.53997802734375) == pytest.approx(0.54, abs=1e-3)
    assert piaf_mm_5min(float("nan")) is None
    assert piaf_mm_5min(-1.0) is None
    assert piaf_mm_5min(600.0) is None

    # mm sur 5 min -> mm/h (x12), seuils identiques au repli AROME 15 min
    assert [rain_slice_from_mm_5min(now, v).rain_level for v in (0.0, 0.05, 0.3, 0.6)] == [1, 2, 3, 4]
    assert rain_slice_from_mm_5min(now, 0.3).rain_mm_h == 3.6


def test_piaf_skips_unpublished_run_reads_the_map_and_caches(tmp_path: Path) -> None:
    piaf_requests: list[httpx.Request] = []
    rejected_runs: set[str] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/pro/piaf/" in url:
            piaf_requests.append(request)
            coverage = request.url.params["coverageid"]
            # Le run le plus récent n'est pas encore publié : le WCS répond 404
            if not rejected_runs or coverage in rejected_runs:
                rejected_runs.add(coverage)
                return httpx.Response(404, text="<mw:fault/>")
            return _piaf_response(request)
        return httpx.Response(404)

    with _make_client(tmp_path, handler) as client:
        r1 = client.get("/v1/rain-nowcast", params={"lat": 43.6712, "lon": -1.4288})
        assert r1.status_code == 200
        body = r1.json()
        assert body["status"] == "fresh"
        assert body["source_model"] == "meteofrance-piaf"
        assert len(body["slices"]) == 12
        assert [s["rain_level"] for s in body["slices"][:3]] == [1, 3, 1]

        # 1 run refusé + 12 échéances, hôte api.meteofrance.fr, en-tête apikey seul
        assert len(piaf_requests) == 13
        req = piaf_requests[-1]
        assert req.url.host == "api.meteofrance.fr"
        assert req.headers["apikey"] == "secret-mf-token-123"
        assert "authorization" not in req.headers
        # La carte entière (toute la France) en GRIB2 : aucun découpage par point dans la requête
        subsets = req.url.params.get_list("subset")
        assert not any(s.startswith(("lat(", "long(")) for s in subsets)
        assert req.url.params["format"] == "application/wmo-grib"
        steps = sorted(_piaf_step(r) for r in piaf_requests[1:])
        assert steps == [300 * i for i in range(1, 13)]

        # Les tranches suivent le run : +5 min, +10 min, …
        from datetime import datetime

        t0 = datetime.fromisoformat(body["slices"][0]["time"].replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(body["slices"][1]["time"].replace("Z", "+00:00"))
        assert (t1 - t0).total_seconds() == 300

        # Deuxième appel au même point : servi par le cache, aucune requête PIAF
        r2 = client.get("/v1/rain-nowcast", params={"lat": 43.67, "lon": -1.43})
        assert r2.json()["slices"] == body["slices"]
        assert len(piaf_requests) == 13

        # D'autres points du même run : lus dans la carte en mémoire, toujours aucune requête PIAF
        for lat, lon in ((48.85, 2.35), (45.76, 4.84), (43.3, 5.37), (50.63, 3.06)):
            other = client.get("/v1/rain-nowcast", params={"lat": lat, "lon": lon}).json()
            assert other["source_model"] == "meteofrance-piaf"
            assert [s["rain_level"] for s in other["slices"][:3]] == [1, 3, 1]
        assert len(piaf_requests) == 13


def test_piaf_unreadable_value_falls_back_to_arome(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/pro/piaf/" in url:
            return httpx.Response(200, content=piaf_filled(600.0))  # au-delà de 500 mm en 5 min : valeur rejetée
        if "/v1/meteofrance" in url and "minutely_15" in url:
            return httpx.Response(200, json=_sample_arome_15m_payload())
        return httpx.Response(404)

    with _make_client(tmp_path, handler) as client:
        body = client.get("/v1/rain-nowcast", params={"lat": 43.65, "lon": -1.45}).json()
        assert body["source_model"] == "meteofrance_arome_france_hd_15min"
        health = client.get("/v1/health").json()
        assert "PIAF" in (health["sources"]["meteofrance-nowcast"]["last_error"] or "")


def test_http_exception_redacts_secrets_in_both_title_and_detail(tmp_path: Path) -> None:
    api_secret = "super-api-secret-xyz"
    mf_secret = "super-mf-secret-abc"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_sample_open_meteo_payload())

    with _make_client(tmp_path, handler, api_key=api_secret, mf_key=mf_secret) as client:
        from app.models import SourceStatus

        async def _failing_proxy(_params: dict[str, str]) -> tuple[None, SourceStatus]:
            return None, SourceStatus(
                status="unavailable",
                provider="open-meteo",
                last_error=f"upstream failed with {api_secret} and {mf_secret}",
            )

        client.app.state.om_collector.proxy_raw_forecast = _failing_proxy  # type: ignore[method-assign]
        resp = client.get(
            "/v1/forecast",
            params={"latitude": 48.85, "longitude": 2.35},
            headers={"X-API-Key": api_secret},
        )
        assert resp.status_code == 503
        problem = resp.json()
        assert "***REDACTED***" in problem["title"]
        assert "***REDACTED***" in problem["detail"]
        assert api_secret not in resp.text
        assert mf_secret not in resp.text


def test_validation_error_redacts_secrets_in_detail(tmp_path: Path) -> None:
    api_secret = "val-api-secret-123"
    mf_secret = "val-mf-secret-456"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_sample_open_meteo_payload())

    with _make_client(tmp_path, handler, api_key=api_secret, mf_key=mf_secret) as client:
        for secret in (api_secret, mf_secret):
            resp = client.get(
                "/v1/weather",
                params={"lat": secret, "lon": 2.35},
                headers={"X-API-Key": api_secret},
            )
            assert resp.status_code == 422
            problem = resp.json()
            assert "***REDACTED***" in problem["detail"]
            assert secret not in resp.text


def test_redact_secret_handles_whitespace_overlap_escaping_and_url_encoding() -> None:
    """redact_secret must handle .env padding, overlapping keys, URL encoding, and escaped strings."""
    settings = Settings(
        METEO_API_KEY="secret\n",
        METEOFRANCE_API_KEY="  prefix-secret-suffix  ",
    )
    msg = (
        "overlap=prefix-secret-suffix raw=secret\n"
        "stripped=secret padded=prefix-secret-suffix "
        "url=prefix-secret-suffix%20%20"
    )
    cleaned = redact_secret(msg, settings)
    assert "secret" not in cleaned
    assert "prefix" not in cleaned
    assert "suffix" not in cleaned
    assert cleaned.count("***REDACTED***") == 5

    special = Settings(
        METEO_API_KEY=r"key$1.*+?[](^)\|end",
        METEOFRANCE_API_KEY="ab+cd/ef=12",
    )
    encoded_msg = (
        r"raw=key$1.*+?[](^)\|end "
        r"escaped=key$1.*+?[](^)\\|end "
        "url=ab%2Bcd%2Fef%3D12"
    )
    cleaned_special = redact_secret(encoded_msg, special)
    assert "key$1" not in cleaned_special
    assert "ab%2Bcd" not in cleaned_special
    assert cleaned_special.count("***REDACTED***") == 3


def test_http_exception_dict_detail_and_validation_error_redact_escaped_secrets(tmp_path: Path) -> None:
    """400 dict detail and 422 RequestValidationError must redact secrets containing backslashes and quotes."""
    api_secret = r"sec\ret'123"
    mf_secret = 'key$1.*+?[](^)\\|"end'

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_sample_open_meteo_payload())

    transport = httpx.MockTransport(handler)
    settings = Settings(
        METEO_DB_PATH=str(tmp_path / "test_cache.db"),
        METEO_API_KEY=api_secret,
        METEOFRANCE_API_KEY=mf_secret,
        OPEN_METEO_BASE_URL="http://open-meteo.local:8080",
        OPEN_METEO_FALLBACK_URL=None,
    )
    app = create_app(settings=settings, http_client=httpx.AsyncClient(transport=transport))

    from fastapi import HTTPException

    @app.get("/_test_dict_400")
    async def _raise_dict_400() -> None:
        raise HTTPException(status_code=400, detail={"k1": api_secret, "nested": [mf_secret]})

    with TestClient(app) as client:
        r400 = client.get("/_test_dict_400", headers={"X-API-Key": api_secret})
        assert r400.status_code == 400
        p400 = r400.json()
        assert "***REDACTED***" in p400["title"]
        assert "***REDACTED***" in p400["detail"]
        for needle in (api_secret, mf_secret, r"sec\\ret", r'\\|"end'):
            assert needle not in r400.text

        for secret in (api_secret, mf_secret):
            r422 = client.get(
                "/v1/weather",
                params={"lat": secret, "lon": 2.35},
                headers={"X-API-Key": api_secret},
            )
            assert r422.status_code == 422
            p422 = r422.json()
            assert "***REDACTED***" in p422["detail"]
            assert secret not in r422.text
            assert secret.replace("\\", "\\\\") not in r422.text


def test_redact_secret_covers_partial_url_quote_plus_and_lowercase_hex() -> None:
    """redact_secret must mask httpx quote_plus (+), path-safe, pchar-safe, and lowercase %xx variants."""
    space_settings = Settings(
        METEO_API_KEY="sec/ret with spaces",
        METEOFRANCE_API_KEY="my-token with spaces",
    )
    httpx_url = str(
        httpx.Request(
            "GET",
            "https://api.meteofrance.fr/test",
            params={"apikey": "my-token with spaces"},
        ).url
    )
    cleaned_url = redact_secret(f"HTTPStatusError for url '{httpx_url}'", space_settings)
    assert "my-token+with+spaces" not in cleaned_url
    assert "my-token" not in cleaned_url
    assert cleaned_url.endswith("?apikey=***REDACTED***'")

    cleaned_path = redact_secret("GET /path/sec/ret%20with%20spaces/tail", space_settings)
    assert cleaned_path == "GET /path/***REDACTED***/tail"

    hex_settings = Settings(
        METEO_API_KEY=r"MySec\ret'123",
        METEOFRANCE_API_KEY=r"tok:en'123\456",
    )
    msg = (
        "lower_full=MySec%5cret%27123 "
        "lower_partial=MySec%5cret'123 "
        "pchar_upper=tok:en'123%5C456 "
        "pchar_lower=tok:en'123%5c456 "
        "wrong_case=mysec%5cret%27123"
    )
    cleaned_hex = redact_secret(msg, hex_settings)
    assert cleaned_hex == (
        "lower_full=***REDACTED*** "
        "lower_partial=***REDACTED*** "
        "pchar_upper=***REDACTED*** "
        "pchar_lower=***REDACTED*** "
        "wrong_case=mysec%5cret%27123"
    )

    mixed_settings = Settings(
        METEO_API_KEY="foo%abbar",
        METEOFRANCE_API_KEY=r"a\b:c",
    )
    mixed_msg = (
        "raw=foo%abbar "
        "wrong_lit=foo%ABbar "
        "enc=foo%25abbar "
        "wrong_enc=foo%25ABbar "
        "mixed_1=a%5cb%3Ac "
        "mixed_2=a%5Cb%3ac"
    )
    assert redact_secret(mixed_msg, mixed_settings) == (
        "raw=***REDACTED*** "
        "wrong_lit=foo%ABbar "
        "enc=***REDACTED*** "
        "wrong_enc=foo%25ABbar "
        "mixed_1=***REDACTED*** "
        "mixed_2=***REDACTED***"
    )

    starlette_settings = Settings(METEOFRANCE_API_KEY="a#b?c%d")
    starlette_msg = "upper=a%23b%3Fc%d lower=a%23b%3fc%d wrong_pct=a%23b%3Fc%D"
    assert redact_secret(starlette_msg, starlette_settings) == (
        "upper=***REDACTED*** lower=***REDACTED*** wrong_pct=a%23b%3Fc%D"
    )


def test_partial_url_encoded_secret_redacted_in_404_and_401_instance(tmp_path: Path) -> None:
    """404 and 401 ProblemDetail.instance must redact partial ASGI-normalized URL secrets."""
    api_secret = r"tok:en'123\456"
    mf_secret = r"sec\ret'123"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_sample_open_meteo_payload())

    with _make_client(tmp_path, handler, api_key=api_secret, mf_key=mf_secret) as client:
        for encoded_path in (
            "/v1/radar/sec%5Cret%27123/frames",
            "/v1/radar/tok:en%27123%5C456/frames",
        ):
            r401 = client.get(encoded_path)
            assert r401.status_code == 401
            p401 = r401.json()
            assert p401["instance"] == "/v1/radar/***REDACTED***/frames"
            assert "123" not in r401.text

            r404 = client.get(encoded_path, headers={"X-API-Key": api_secret})
            assert r404.status_code == 404
            p404 = r404.json()
            assert p404["instance"] == "/v1/radar/***REDACTED***/frames"
            assert "123" not in r404.text

    starlette_cases = [
        (r"key$1.*+?[](^)\|end", "/v1/radar/key%241.%2A%2B%3F%5B%5D%28%5E%29%5C%7Cend/frames", "key$1"),
        (r"a[b]c\d", "/v1/radar/a%5Bb%5Dc%5Cd/frames", "a[b]c"),
        ("my secret\\123", "/v1/radar/my%20secret%5C123/frames", "my secret"),
        ("a#b?c%d", "/v1/radar/a%23b%3Fc%25d/frames", "a%23b"),
    ]
    for idx, (secret, encoded_path, leak_marker) in enumerate(starlette_cases):
        case_dir = tmp_path / f"starlette_{idx}"
        case_dir.mkdir()
        with _make_client(case_dir, handler, api_key=secret, mf_key=secret) as client:
            r401 = client.get(encoded_path)
            assert r401.status_code == 401
            assert r401.json()["instance"] == "/v1/radar/***REDACTED***/frames"
            assert leak_marker not in r401.text
            assert secret not in r401.text

            r404 = client.get(encoded_path, headers={"X-API-Key": secret})
            assert r404.status_code == 404
            assert r404.json()["instance"] == "/v1/radar/***REDACTED***/frames"
            assert leak_marker not in r404.text
            assert secret not in r404.text

