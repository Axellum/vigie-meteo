"""`/v1/forecast` without the SQLite cache: the raw proxy neither reads nor writes `cache_entries` (default), the old behaviour is back with
`METEO_PROXY_FORECAST_TTL_SECONDS=90`, and the other routes keep their cache. No network: simulated transport.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.cache import CacheStore
from app.collectors.open_meteo import OpenMeteoCollector
from app.config import Settings
from tests.test_api import _make_client, _sample_open_meteo_payload

PARAMS = {"latitude": 47.66, "longitude": -2.76, "models": "meteofrance_seamless", "current": "temperature_2m"}


class Upstream:
    """A simulated Open-Meteo: counts its calls, can be switched off."""

    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.up = True

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        return httpx.Response(200, json=_sample_open_meteo_payload()) if self.up else httpx.Response(503)


class CacheSpy:
    """Counts the reads and writes of the `cache_entries` table made through `CacheStore`."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.reads = 0
        self.writes = 0
        spy = self
        original_get, original_set = CacheStore.aget_cache, CacheStore.aset_cache

        async def counting_get(store: CacheStore, cache_key: str) -> Any:
            spy.reads += 1
            return await original_get(store, cache_key)

        async def counting_set(store: CacheStore, cache_key: str, provider: str, payload: Any) -> float:
            spy.writes += 1
            return await original_set(store, cache_key, provider, payload)

        monkeypatch.setattr(CacheStore, "aget_cache", counting_get)
        monkeypatch.setattr(CacheStore, "aset_cache", counting_set)


def count_rows(client, table: str) -> int:  # type: ignore[no-untyped-def]
    cache = client.app.state.cache
    with cache._lock:
        return int(cache._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def circuit_row(client) -> dict[str, Any] | None:  # type: ignore[no-untyped-def]
    cache = client.app.state.cache
    with cache._lock:
        row = cache._conn.execute("SELECT * FROM circuit_state WHERE provider = 'open-meteo'").fetchone()
    return dict(row) if row is not None else None


def raw_key(params: dict[str, Any]) -> str:
    """The cache key `proxy_raw_forecast` would use."""
    return "om:raw:" + "&".join(f"{k}={v}" for k, v in sorted((k, str(v)) for k, v in params.items()))


def test_default_is_no_cache() -> None:
    assert Settings(_env_file=None).proxy_forecast_ttl_seconds == 0
    assert Settings(_env_file=None, METEO_PROXY_FORECAST_TTL_SECONDS=90).proxy_forecast_ttl_seconds == 90
    assert Settings(_env_file=None).forecast_ttl_seconds == 900  # the other routes keep their duration


def test_raw_forecast_reads_and_writes_nothing_in_sqlite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    upstream = Upstream()
    spy = CacheSpy(monkeypatch)
    with _make_client(tmp_path, upstream) as client:
        for index in range(5):
            params = PARAMS if index < 3 else {**PARAMS, "longitude": -2.0 - index}  # same point, then other points
            response = client.get("/v1/forecast", params=params)
            assert response.status_code == 200
            assert response.json() == _sample_open_meteo_payload()  # the body is Open-Meteo's, unchanged
            assert response.headers["x-cache-status"] == "fresh" and response.headers["x-cache-age"] == "0"
            assert response.headers["cache-control"] == "public, max-age=0"  # nothing is kept: a client asks again
        assert len(upstream.calls) == 5  # no answer is reused
        assert (spy.reads, spy.writes) == (0, 0)
        assert count_rows(client, "cache_entries") == 0


def test_the_old_behaviour_comes_back_with_ninety_seconds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    upstream = Upstream()
    spy = CacheSpy(monkeypatch)
    with _make_client(tmp_path, upstream, METEO_PROXY_FORECAST_TTL_SECONDS=90) as client:
        first = client.get("/v1/forecast", params=PARAMS)
        second = client.get("/v1/forecast", params=PARAMS)
        assert first.status_code == second.status_code == 200 and len(upstream.calls) == 1  # the second one comes from the cache
        assert first.headers["cache-control"] == "public, max-age=90"
        assert spy.writes == 1 and spy.reads == 2
        assert count_rows(client, "cache_entries") == 1


def test_the_other_routes_keep_their_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    upstream = Upstream()
    spy = CacheSpy(monkeypatch)
    with _make_client(tmp_path, upstream) as client:  # the default: no cache for /v1/forecast only
        marine = {"latitude": 47.6, "longitude": -3.0, "hourly": "wave_height"}
        assert client.get("/v1/marine", params=marine).status_code == 200
        assert client.get("/v1/marine", params=marine).status_code == 200
        assert len(upstream.calls) == 1  # /v1/marine: the second answer is the cached one
        assert spy.writes == 1 and count_rows(client, "cache_entries") == 1
        assert client.get("/v1/weather", params={"lat": 47.66, "lon": -2.76}).status_code == 200
        assert count_rows(client, "cache_entries") >= 2  # /v1/weather still stores the forecast it reads


def test_without_cache_an_old_entry_is_never_served_stale(tmp_path: Path) -> None:
    """Open-Meteo is down and an old answer sits in `cache_entries` (left by a previous run with a cache): the route says 503, not `stale`."""
    upstream = Upstream()
    upstream.up = False
    with _make_client(tmp_path, upstream) as client:
        client.app.state.cache.set_cache(raw_key(PARAMS), "open-meteo", _sample_open_meteo_payload())
        response = client.get("/v1/forecast", params=PARAMS)
        assert response.status_code == 503 and "x-cache-status" not in response.headers
        assert len(upstream.calls) == 1


def test_the_same_old_entry_is_served_stale_with_a_cache(tmp_path: Path) -> None:
    """The counterpart of the test above (it proves the seeded key is the one the route reads): with 90 s the old answer is served `stale`."""
    upstream = Upstream()
    upstream.up = False
    with _make_client(tmp_path, upstream, METEO_PROXY_FORECAST_TTL_SECONDS=90) as client:
        cache = client.app.state.cache
        cache.set_cache(raw_key(PARAMS), "open-meteo", _sample_open_meteo_payload())
        with cache._lock:
            cache._conn.execute("UPDATE cache_entries SET updated_at_ts = updated_at_ts - 200")
            cache._conn.commit()
        response = client.get("/v1/forecast", params=PARAMS)
        assert response.status_code == 200 and response.headers["x-cache-status"] == "stale"


def test_the_circuit_breaker_still_works_without_cache(tmp_path: Path) -> None:
    upstream = Upstream()
    upstream.up = False
    with _make_client(tmp_path, upstream, fail_threshold=2) as client:
        assert client.get("/v1/forecast", params=PARAMS).status_code == 503
        assert circuit_row(client)["fail_count"] == 1  # type: ignore[index]
        assert client.get("/v1/forecast", params=PARAMS).status_code == 503
        assert len(upstream.calls) == 2
        assert circuit_row(client)["open_until_ts"] > 0  # type: ignore[index]  # opened by the second failure
        assert client.get("/v1/health").json()["sources"]["open-meteo"]["circuit_open"] is True

        refused = client.get("/v1/forecast", params=PARAMS)  # circuit open: Open-Meteo is not asked
        assert refused.status_code == 503 and len(upstream.calls) == 2

        # The cooldown is over and Open-Meteo is back: one answer closes the circuit.
        cache = client.app.state.cache
        with cache._lock:
            cache._conn.execute("UPDATE circuit_state SET open_until_ts = 0 WHERE provider = 'open-meteo'")
            cache._conn.commit()
        upstream.up = True
        assert client.get("/v1/forecast", params=PARAMS).status_code == 200
        row = circuit_row(client)
        assert row["fail_count"] == 0 and row["last_error"] is None and row["last_success_ts"] is not None  # type: ignore[index]
        assert client.get("/v1/health").json()["sources"]["open-meteo"]["circuit_open"] is False


def test_a_success_clears_earlier_failures_at_once(tmp_path: Path) -> None:
    """Two failures, then a success: the next failure counts as the first again, not as the third in a row."""
    upstream = Upstream()
    with _make_client(tmp_path, upstream, fail_threshold=3) as client:
        assert client.get("/v1/forecast", params=PARAMS).status_code == 200  # a clean start (success recorded)
        upstream.up = False
        client.get("/v1/forecast", params=PARAMS)
        client.get("/v1/forecast", params=PARAMS)
        assert circuit_row(client)["fail_count"] == 2  # type: ignore[index]
        upstream.up = True
        assert client.get("/v1/forecast", params=PARAMS).status_code == 200  # the breaker had failures to forget: written now
        assert circuit_row(client)["fail_count"] == 0  # type: ignore[index]


def test_the_breaker_is_written_rarely_when_all_goes_well(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A clean breaker is written at most once a minute per worker (so `/v1/health` keeps a recent `last_success_at`), not on every answer."""
    recorded: list[str] = []
    original = CacheStore.record_success

    def counting(store: CacheStore, provider: str) -> None:
        recorded.append(provider)
        original(store, provider)

    monkeypatch.setattr(CacheStore, "record_success", counting)
    upstream = Upstream()
    with _make_client(tmp_path, upstream) as client:
        for _ in range(6):
            assert client.get("/v1/forecast", params=PARAMS).status_code == 200
        assert recorded == ["open-meteo"]  # the first answer only
        assert client.get("/v1/health").json()["sources"]["open-meteo"]["status"] == "fresh"


async def test_simultaneous_identical_calls_make_one_upstream_call_without_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[httpx.Request] = []

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        await asyncio.sleep(0.1)  # long enough for all the callers to be waiting for the same answer
        return httpx.Response(200, json=_sample_open_meteo_payload())

    spy = CacheSpy(monkeypatch)
    settings = Settings(_env_file=None, METEO_DB_PATH=str(tmp_path / "flight.db"), OPEN_METEO_BASE_URL="http://open-meteo.local:8080")
    cache = CacheStore(settings.db_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)) as client:
        collector = OpenMeteoCollector(client, cache, settings)
        results = await asyncio.gather(*(collector.proxy_raw_forecast(dict(PARAMS)) for _ in range(6)))
        another = await collector.proxy_raw_forecast(dict(PARAMS))  # once they are done, the next call asks again
    cache.close()
    assert len(calls) == 2  # six simultaneous callers, one request; then one more for the later call
    assert all(payload == _sample_open_meteo_payload() and status.status == "fresh" for payload, status in [*results, another])
    assert (spy.reads, spy.writes) == (0, 0)
