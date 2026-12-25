"""Réponses prêtes de `/v1/weather` et `/v1/compact` (les octets gardés) et `Cache-Control` des proxys `/v1/forecast` et `/v1/marine`.

Aucun réseau : transport simulé ; l'âge d'une entrée se règle dans la base SQLite du cache.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from app.main import ready_until, render_ready
from app.models import UnifiedWeatherResponse
from tests.test_api import _make_client, _piaf_response, _sample_arome_15m_payload, _sample_open_meteo_payload
from tests.test_forecast_cache import PARAMS, age_entries

PARIS = {"lat": 48.8566, "lon": 2.3522}


def counting_handler(calls: list[str], state: dict[str, bool] | None = None):  # type: ignore[no-untyped-def]
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if state is not None and not state["up"]:
            return httpx.Response(503)
        url = str(request.url)
        if "/v1/meteofrance" in url or "/v1/forecast" in url:
            return httpx.Response(200, json=_sample_open_meteo_payload())
        if "/v1/marine" in url:
            return httpx.Response(200, json={"hourly": {"wave_height": [1.0]}})
        if "/pro/piaf/" in url:
            return _piaf_response(request)
        return httpx.Response(404)

    return handler


def max_age(response: httpx.Response) -> int:
    value = response.headers["cache-control"]
    assert value.startswith("public, max-age="), value
    return int(value.rsplit("=", 1)[1])


# ------------------------------------------------------------------------------------------------ /v1/weather, /v1/compact


def test_weather_is_served_ready_without_reading_the_sources_again(tmp_path: Path) -> None:
    calls: list[str] = []
    with _make_client(tmp_path, counting_handler(calls)) as client:
        first = client.get("/v1/weather", params=PARIS)
        assert first.status_code == 200 and calls
        upstream = len(calls)
        second = client.get("/v1/weather", params=PARIS)
        assert second.status_code == 200 and second.content == first.content and len(calls) == upstream
        assert second.headers["content-type"] == "application/json"
        assert 0 < max_age(second) <= max_age(first) <= 180
        # Le format est celui du modèle de réponse, encodé comme FastAPI l'encode
        model = UnifiedWeatherResponse.model_validate_json(first.content)
        assert render_ready(model) == first.content
        assert first.json()["current"]["temperature_c"] == 12.4
        # Un autre point, ou un autre nombre de jours : une autre réponse
        client.get("/v1/weather", params={**PARIS, "days": 2})
        client.get("/v1/weather", params={"lat": 45.76, "lon": 4.84})
        assert len(calls) > upstream


def test_a_ready_weather_answer_expires_with_its_cache_duration(tmp_path: Path) -> None:
    calls: list[str] = []
    with _make_client(tmp_path, counting_handler(calls)) as client:
        first = client.get("/v1/weather", params=PARIS)
        cache = client.app.state.cache
        with cache._lock:
            cache._conn.execute("UPDATE ready_responses SET expires_at_ts = ?", (time.time() - 1,))
            cache._conn.commit()
        upstream = len(calls)
        again = client.get("/v1/weather", params=PARIS)
        # Redessinée (`generated_at` plus récent) ; les sources elles-mêmes sont encore dans leur cache SQLite
        assert again.json()["generated_at"] >= first.json()["generated_at"] and again.content != first.content
        assert len(calls) == upstream


def test_a_weather_answer_with_a_stale_source_is_not_kept(tmp_path: Path) -> None:
    calls: list[str] = []
    state = {"up": True}
    with _make_client(tmp_path, counting_handler(calls, state)) as client:
        client.app.state.settings.forecast_ttl_seconds = 0
        client.get("/v1/weather", params=PARIS)
        cache = client.app.state.cache
        with cache._lock:
            cache._conn.execute("DELETE FROM ready_responses")
            cache._conn.commit()
        state["up"] = False
        stale = client.get("/v1/weather", params=PARIS)
        assert stale.status_code == 200 and stale.json()["sources"]["forecast"]["status"] == "stale"
        assert stale.headers["cache-control"] == "public, max-age=180"
        # Celle-ci est encodée par FastAPI (`response_model`) : une réponse prête aurait eu exactement les mêmes octets
        assert render_ready(UnifiedWeatherResponse.model_validate_json(stale.content)) == stale.content
        before = len(calls)
        client.get("/v1/weather", params=PARIS)
        assert len(calls) > before  # pas gardée : la requête suivante redemande la source
        assert cache.get_ready(f"ready:weather:{PARIS['lat']!r}:{PARIS['lon']!r}:4") is None


def test_compact_is_served_ready_too(tmp_path: Path) -> None:
    calls: list[str] = []
    with _make_client(tmp_path, counting_handler(calls)) as client:
        first = client.get("/v1/compact", params={"lat": 48.85, "lon": 2.35})
        upstream = len(calls)
        second = client.get("/v1/compact", params={"lat": 48.85, "lon": 2.35})
        assert second.content == first.content and len(calls) == upstream and len(first.content) < 4096
        assert first.json()["temp_c"] == 12.4 and first.json()["rain_1h_max"] == 3
        assert 0 < max_age(second) <= 180


def test_the_compact_answer_says_what_is_missing(tmp_path: Path) -> None:
    state = {"forecast": False, "rain": False}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/pro/piaf/" in url:
            return _piaf_response(request) if state["rain"] else httpx.Response(503)
        if "minutely_15" in url or not state["forecast"]:
            return httpx.Response(503)
        return httpx.Response(200, json=_sample_open_meteo_payload())

    point = {"lat": 48.85, "lon": 2.35}
    with _make_client(tmp_path, handler) as client:
        for route in ("/v1/weather", "/v1/compact"):  # la même panne, le même code
            assert client.get(route, params=point).status_code == 503

        def repaired(source: str) -> None:
            state[source] = True
            for provider in ("open-meteo", "open-meteo-fallback", "meteofrance-nowcast"):
                client.app.state.cache.record_success(provider)  # le disjoncteur a fini d'attendre

        repaired("forecast")
        for _ in range(2):  # pas gardée prête : la pluie revient dès que sa source revient
            answer = client.get("/v1/compact", params=point).json()
            assert (answer["temp_c"], answer["rain_1h_max"], answer["missing"]) == (12.4, None, ["rain_nowcast"])
        repaired("rain")
        answer = client.get("/v1/compact", params=point).json()
        assert (answer["rain_1h_max"], answer["missing"], answer["stale"]) == (3, [], False)


def test_a_rain_answer_without_any_value_is_missing_too(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "/pro/piaf/" in str(request.url):
            return httpx.Response(503)
        rain = _sample_arome_15m_payload()["minutely_15"] | {"precipitation": [None] * 4}  # un point hors d'AROME HD
        return httpx.Response(200, json=_sample_open_meteo_payload() | {"minutely_15": rain})

    with _make_client(tmp_path, handler) as client:
        answer = client.get("/v1/compact", params={"lat": 48.85, "lon": 2.35}).json()
    assert (answer["rain_1h_max"], answer["missing"]) == (None, ["rain_nowcast"])


def test_a_ready_answer_never_outlives_the_next_model_hour() -> None:
    noon = datetime(2026, 11, 29, 12, 0, tzinfo=UTC).timestamp()
    assert ready_until(noon + 60, 180) == noon + 240
    assert ready_until(noon + 3500, 180) == noon + 3600  # coupée à 13 h
    assert ready_until(noon + 3599.5, 180) == noon + 3600


def test_expired_ready_answers_are_dropped(tmp_path: Path) -> None:
    with _make_client(tmp_path, counting_handler([])) as client:
        cache = client.app.state.cache
        cache.set_ready("old", b"{}", time.time() - 5)
        assert cache.get_ready("old") is None
        cache._ready_purged_at = 0.0
        cache.set_ready("new", b'{"a":1}', time.time() + 60)
        with cache._lock:
            keys = [row[0] for row in cache._conn.execute("SELECT cache_key FROM ready_responses")]
        assert keys == ["new"] and cache.get_ready("new")[0] == b'{"a":1}'  # type: ignore[index]


# ------------------------------------------------------------------------------------------------ /v1/forecast, /v1/marine


def test_forecast_cache_control_follows_the_time_left_in_the_cache(tmp_path: Path) -> None:
    state = {"up": True}
    with _make_client(tmp_path, counting_handler([], state), METEO_PROXY_FORECAST_TTL_SECONDS=90) as client:  # the old default, now 0
        first = client.get("/v1/forecast", params=PARAMS)
        assert first.headers["cache-control"] == "public, max-age=90"  # METEO_PROXY_FORECAST_TTL_SECONDS
        assert json.loads(first.content) == _sample_open_meteo_payload()  # le corps ne change pas
        age_entries(client, 80)
        assert client.get("/v1/forecast", params=PARAMS).headers["cache-control"] == "public, max-age=10"
        state["up"] = False
        age_entries(client, 200)
        stale = client.get("/v1/forecast", params=PARAMS)
        assert stale.headers["x-cache-status"] == "stale" and stale.headers["cache-control"] == "no-cache"


def test_marine_cache_control_follows_its_fifteen_minutes(tmp_path: Path) -> None:
    with _make_client(tmp_path, counting_handler([])) as client:
        params = {"latitude": 47.6, "longitude": -3.0, "hourly": "wave_height"}
        first = client.get("/v1/marine", params=params)
        assert first.headers["cache-control"] == "public, max-age=900" and first.json() == {"hourly": {"wave_height": [1.0]}}
        age_entries(client, 300)
        assert client.get("/v1/marine", params=params).headers["cache-control"] == "public, max-age=600"
