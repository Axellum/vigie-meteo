"""Le disjoncteur et `/v1/health` disent vrai : une demande refusée, une adresse de secours, un succès ancien (sans réseau)."""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.cache import CacheStore
from app.collectors.base import ResilientCollector
from app.collectors.open_meteo import FALLBACK_BREAKER, OpenMeteoCollector
from app.config import Settings
from app.main import create_app

PRIMARY = "http://open-meteo.local:8080"
FALLBACK = "https://secours.example"


def settings(tmp_path: Path, **extra: object) -> Settings:
    return Settings(
        METEO_DB_PATH=str(tmp_path / "cache.db"),
        OPEN_METEO_BASE_URL=PRIMARY,
        OPEN_METEO_FALLBACK_URL=FALLBACK,
        METEO_CIRCUIT_FAIL_THRESHOLD=3,
        **extra,
    )


@pytest.mark.parametrize("without_cache", [True, False])
@pytest.mark.parametrize(("status", "opens"), [(400, False), (422, False), (401, True), (404, True), (429, True), (502, True)])
async def test_a_request_the_source_refuses_is_not_an_outage(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, status: int, opens: bool, without_cache: bool
) -> None:
    cfg = settings(tmp_path)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(status, json={"error": True})))
    collector = ResilientCollector(client, CacheStore(cfg.db_path), cfg)
    collector.provider_name = "open-meteo"
    for n in range(4):
        if without_cache:
            payload, answer = await collector.fetch_without_cache(f"k{n}", PRIMARY, params={"latitude": 999})
        else:
            payload, answer = await collector.fetch_with_cache(f"k{n}", PRIMARY, 900, params={"latitude": 999})
        assert payload is None and answer.status == "unavailable" and str(status) in (answer.last_error or "")
    assert collector._cache.is_circuit_open("open-meteo") is opens
    refused = [r.getMessage() for r in caplog.records if "refuse une demande" in r.getMessage()]
    assert len(refused) == (0 if opens else 4) and not any("latitude" in line for line in refused)


async def test_the_fallback_does_not_hide_that_the_primary_is_down(tmp_path: Path) -> None:
    calls = {"primary": 0, "fallback": 0}

    def upstream(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith(PRIMARY):
            calls["primary"] += 1
            raise httpx.ConnectTimeout("panne")
        calls["fallback"] += 1
        return httpx.Response(200, json={"hourly": {"time": []}})

    cfg = settings(tmp_path)
    cache = CacheStore(cfg.db_path)
    collector = OpenMeteoCollector(httpx.AsyncClient(transport=httpx.MockTransport(upstream)), cache, cfg)
    for n in range(8):
        payload, status, *_ = await collector.get_france_forecast(43.0 + n, 1.0)
        assert payload is not None and status.status == "fresh"
    assert calls == {"primary": 3, "fallback": 8}  # l'instance morte n'est plus attendue après trois échecs
    assert cache.is_circuit_open("open-meteo") and not cache.is_circuit_open(FALLBACK_BREAKER)


@pytest.mark.parametrize(
    ("provider", "fresh_age", "stale_age"),
    [("open-meteo", 3600, 2 * 86400), ("meteofrance-nowcast", 600, 7200), ("meteofrance-dpclim", 86400, 3 * 86400)],
)
def test_an_old_success_is_not_fresh(tmp_path: Path, provider: str, fresh_age: int, stale_age: int) -> None:
    cfg = settings(tmp_path, METEOFRANCE_API_KEY="cle-d-essai")
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    with TestClient(create_app(settings=cfg, http_client=client)) as api:
        cache: CacheStore = api.app.state.cache
        for age, expected in ((fresh_age, "fresh"), (stale_age, "stale")):
            cache.record_success(provider)
            cache._conn.execute("UPDATE circuit_state SET last_success_ts = ?", (time.time() - age,))
            cache._conn.commit()
            assert api.get("/v1/health").json()["sources"][provider]["status"] == expected
