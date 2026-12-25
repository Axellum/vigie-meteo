"""Unit and multiprocess integration tests for Prometheus metrics (`GET /metrics`)."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from datetime import timedelta
from functools import partial
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app.collectors.meteofrance import PiafRun
from app.config import Settings
from app.main import create_app
from app.metrics import RuntimeStatsCollector, render_metrics
from app.piaf_grid import grid_bounds, piaf_tile_png
from app.tile_store import Prerenderer, TileStore
from tests.test_api import _sample_arome_15m_payload
from tests.test_piaf_tiles import PARIS as PIAF_PARIS
from tests.test_piaf_tiles import RUN_TIME, make_piaf_grid
from tests.test_piaf_tiles import place_in_tile as piaf_place
from tests.test_quota import OUTAGE_BODY, PEAROME, PIAF, Clock, make_client, quota_on
from tests.test_security import _sample_open_meteo_payload


def _sample_value(text: str, metric_name: str, **labels: str) -> float:
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == metric_name and all(sample.labels.get(k) == v for k, v in labels.items()):
                return float(sample.value)
    return 0.0


def _has_metric(text: str, metric_name: str) -> bool:
    return any(family.name == metric_name or any(s.name == metric_name for s in family.samples) for family in text_string_to_metric_families(text))


def _make_api_client(
    tmp_path: Path,
    *,
    api_key: str | None = None,
    state: dict[str, str] | None = None,
    db_name: str = "metrics_test.db",
) -> TestClient:
    mode = state or {"open_meteo": "ok"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "open-meteo.local":
            if mode["open_meteo"] == "fail":
                return httpx.Response(503)
            # La pluie des quarts d'heure à venir comprise : sans elle, `/v1/compact` dit ce qui manque et sa réponse n'est pas gardée prête.
            return httpx.Response(200, json=_sample_open_meteo_payload() | {"minutely_15": _sample_arome_15m_payload()["minutely_15"]})
        return httpx.Response(404)

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = Settings(
        METEO_DB_PATH=str(tmp_path / db_name),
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


def test_metrics_route_normalization_public_access_and_zero_pii(tmp_path: Path) -> None:
    """`/metrics` is exempt from METEO_API_KEY, omitted from OpenAPI, normalizes routes, and leaks zero PII."""
    secret = "my-secret-api-key-999"
    with _make_api_client(tmp_path, api_key=secret) as client:
        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        assert "/metrics" not in openapi.json()["paths"]

        before_weather = _sample_value(
            client.get("/metrics").text,
            "meteo_api_http_requests_total",
            method="GET",
            route="/v1/weather",
            status="200",
        )
        before_unmatched_404 = _sample_value(
            client.get("/metrics").text,
            "meteo_api_http_requests_total",
            method="GET",
            route="__unmatched__",
            status="404",
        )
        before_unmatched_401 = _sample_value(
            client.get("/metrics").text,
            "meteo_api_http_requests_total",
            method="GET",
            route="__unmatched__",
            status="401",
        )

        ok_resp = client.get(
            "/v1/weather",
            params={"lat": 48.8566, "lon": 2.3522},
            headers={"X-API-Key": secret, "X-Forwarded-For": "203.0.113.42"},
        )
        assert ok_resp.status_code == 200

        not_found = client.get(
            "/v1/unknown/48.8566/2.3522/user@example.com",
            headers={"X-API-Key": secret},
        )
        assert not_found.status_code == 404

        unauth = client.get(f"/v1/weather/{secret}?email=user@example.com")
        assert unauth.status_code == 401

        # `/metrics` itself succeeds without X-API-Key
        scrape = client.get("/metrics")
        assert scrape.status_code == 200
        assert scrape.headers["content-type"].startswith("text/plain")
        body = scrape.text

        assert (
            _sample_value(
                body,
                "meteo_api_http_requests_total",
                method="GET",
                route="/v1/weather",
                status="200",
            )
            == before_weather + 1
        )
        assert (
            _sample_value(
                body,
                "meteo_api_http_requests_total",
                method="GET",
                route="__unmatched__",
                status="404",
            )
            == before_unmatched_404 + 1
        )
        assert (
            _sample_value(
                body,
                "meteo_api_http_requests_total",
                method="GET",
                route="__unmatched__",
                status="401",
            )
            == before_unmatched_401 + 1
        )
        assert _sample_value(body, "meteo_api_http_request_duration_seconds_count", method="GET", route="/v1/weather") >= 1
        assert _sample_value(body, "meteo_api_sqlite_database_bytes", db="meteo_cache") > 0

        # Zero PII / secret / raw coordinate leakage
        assert "48.8566" not in body
        assert "2.3522" not in body
        assert "203.0.113.42" not in body
        assert "user@example.com" not in body
        assert secret not in body
        assert not re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", body)


def test_metrics_handles_quota_none_gracefully(tmp_path: Path) -> None:
    """When SharedQuota is disabled or omitted (`quota is None`), `/metrics` still returns 200."""
    with _make_api_client(tmp_path) as client:
        assert client.app.state.quota is None
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert not _has_metric(resp.text, "meteo_api_mf_quota_limit")
        assert _has_metric(resp.text, "meteo_api_sqlite_database_bytes")


async def test_shared_quota_grants_waits_429_split_and_snapshot_stats(tmp_path: Path) -> None:
    """SharedQuota records grants, wait histogram, 429 backend_868500 vs api_key split, and live gauges."""
    clock = Clock()
    quota = quota_on(tmp_path, clock, limit=45, reserve=15)
    try:
        class _State:
            pass

        class _App:
            state = _State()

        _App.state.quota = quota
        _App.state.cache = None

        before_piaf_grants = _sample_value(
            render_metrics(_App()).decode(), "meteo_api_mf_quota_grants_total", api="piaf", bulk="false"
        )
        before_bulk_grants = _sample_value(
            render_metrics(_App()).decode(), "meteo_api_mf_quota_grants_total", api="pearome", bulk="true"
        )
        before_wait_count = _sample_value(
            render_metrics(_App()).decode(), "meteo_api_mf_quota_wait_seconds_count", api="pearome"
        )
        before_wait_sum = _sample_value(
            render_metrics(_App()).decode(), "meteo_api_mf_quota_wait_seconds_sum", api="pearome"
        )
        before_429_key = _sample_value(
            render_metrics(_App()).decode(), "meteo_api_mf_429_total", api="pearome", kind="api_key"
        )
        before_429_backend = _sample_value(
            render_metrics(_App()).decode(), "meteo_api_mf_429_total", api="pearome", kind="backend_868500"
        )

        answers = [
            httpx.Response(200),
            httpx.Response(429, headers={"Retry-After": "20"}, text='{"code":"900802"}'),
            httpx.Response(429, text=OUTAGE_BODY),
            httpx.Response(200),
        ]
        async with make_client(quota, lambda _req: answers.pop(0)) as client:
            assert (await client.get(PIAF)).status_code == 200
            assert (await client.get(PEAROME)).status_code == 429

            # While blocked, snapshot_stats and RuntimeStatsCollector report blocked=1
            mid_text = render_metrics(_App()).decode()
            assert _sample_value(mid_text, "meteo_api_mf_quota_limit") == 45.0
            assert _sample_value(mid_text, "meteo_api_mf_quota_reserve") == 15.0
            assert _sample_value(mid_text, "meteo_api_mf_quota_window_requests", api="piaf") == 1.0
            assert _sample_value(mid_text, "meteo_api_mf_quota_window_requests", api="pearome") == 1.0
            assert _sample_value(mid_text, "meteo_api_mf_quota_window_requests", api="all") == 2.0
            assert _sample_value(mid_text, "meteo_api_mf_quota_ratio") == pytest.approx(2.0 / 45.0)
            assert _sample_value(mid_text, "meteo_api_mf_quota_blocked", api="pearome") == 1.0
            assert _sample_value(mid_text, "meteo_api_mf_quota_blocked", api="piaf") == 0.0

            # Next pearome call waits 20s and receives backend_868500 429 (strikes=2 -> 60s), then recovers
            assert (await client.get(PEAROME)).status_code == 429
            assert (await client.get(PEAROME)).status_code == 200

        after_text = render_metrics(_App()).decode()
        assert _sample_value(after_text, "meteo_api_mf_quota_grants_total", api="piaf", bulk="false") == before_piaf_grants + 1
        assert _sample_value(after_text, "meteo_api_mf_quota_grants_total", api="pearome", bulk="true") == before_bulk_grants + 3
        assert _sample_value(after_text, "meteo_api_mf_quota_wait_seconds_count", api="pearome") == before_wait_count + 3
        assert _sample_value(after_text, "meteo_api_mf_quota_wait_seconds_sum", api="pearome") == pytest.approx(
            before_wait_sum + 80.0, abs=0.01
        )
        assert _sample_value(after_text, "meteo_api_mf_429_total", api="pearome", kind="api_key") == before_429_key + 1
        assert _sample_value(after_text, "meteo_api_mf_429_total", api="pearome", kind="backend_868500") == before_429_backend + 1
        assert _sample_value(after_text, "meteo_api_mf_quota_blocked", api="pearome") == 0.0
        assert _sample_value(after_text, "meteo_api_sqlite_database_bytes", db="meteofrance_quota") > 0

        # Ensure RuntimeStatsCollector runs cleanly in isolation
        assert list(RuntimeStatsCollector(_App()).collect())
    finally:
        quota.close()


def test_sqlite_cache_and_ready_cache_metrics(tmp_path: Path) -> None:
    """sqlite_cache records miss -> fresh_hit -> stale_hit, and sqlite_ready records miss -> hit."""
    state = {"open_meteo": "ok"}
    with _make_api_client(tmp_path, state=state) as client:
        base = client.get("/metrics").text
        b_cache_miss = _sample_value(base, "meteo_api_cache_requests_total", cache="sqlite_cache", outcome="miss")
        b_cache_fresh = _sample_value(base, "meteo_api_cache_requests_total", cache="sqlite_cache", outcome="fresh_hit")
        b_cache_stale = _sample_value(base, "meteo_api_cache_requests_total", cache="sqlite_cache", outcome="stale_hit")
        b_ready_miss = _sample_value(base, "meteo_api_cache_requests_total", cache="sqlite_ready", outcome="miss")
        b_ready_hit = _sample_value(base, "meteo_api_cache_requests_total", cache="sqlite_ready", outcome="hit")

        # 1st /v1/weather: ready miss, 2 sqlite_cache misses (forecast days=4 + rain15m)
        r1 = client.get("/v1/weather", params={"lat": 48.85, "lon": 2.35})
        assert r1.status_code == 200
        # 2nd /v1/weather: ready hit (no sqlite_cache lookup)
        r2 = client.get("/v1/weather", params={"lat": 48.85, "lon": 2.35})
        assert r2.status_code == 200

        # /v1/compact: ready miss, sqlite_cache miss (forecast days=1) + fresh_hit (rain15m), then ready hit
        c1 = client.get("/v1/compact", params={"lat": 48.85, "lon": 2.35})
        assert c1.status_code == 200
        c2 = client.get("/v1/compact", params={"lat": 48.85, "lon": 2.35})
        assert c2.status_code == 200

        mid = client.get("/metrics").text
        assert _sample_value(mid, "meteo_api_cache_requests_total", cache="sqlite_ready", outcome="miss") == b_ready_miss + 2
        assert _sample_value(mid, "meteo_api_cache_requests_total", cache="sqlite_ready", outcome="hit") == b_ready_hit + 2
        assert _sample_value(mid, "meteo_api_cache_requests_total", cache="sqlite_cache", outcome="miss") == b_cache_miss + 3
        assert _sample_value(mid, "meteo_api_cache_requests_total", cache="sqlite_cache", outcome="fresh_hit") == b_cache_fresh + 1

        # Expire forecast TTL + drop ready_responses and fail upstream -> 2 stale_hits (forecast + rain15m)
        cache = client.app.state.cache
        with cache._lock:
            cache._conn.execute("DELETE FROM ready_responses")
            cache._conn.execute("UPDATE cache_entries SET updated_at_ts = ?", (time.time() - 3600,))
            cache._conn.commit()
        state["open_meteo"] = "fail"
        r3 = client.get("/v1/weather", params={"lat": 48.85, "lon": 2.35})
        assert r3.status_code == 200
        assert r3.json()["sources"]["forecast"]["status"] == "stale"

        after = client.get("/metrics").text
        assert _sample_value(after, "meteo_api_cache_requests_total", cache="sqlite_cache", outcome="stale_hit") == b_cache_stale + 2


def test_tile_store_and_prerender_metrics_without_double_miss(tmp_path: Path) -> None:
    """TileStore avoids double-counting misses on `/v1/rain-nowcast/tiles/...` and Prerenderer exports timings/tiles."""
    dry = make_piaf_grid(rain_at=None)
    wet = make_piaf_grid(rain_at=PIAF_PARIS, mm_5min=0.4, half=4)

    with _make_api_client(tmp_path) as client:
        base = client.get("/metrics").text
        b_tile_miss = _sample_value(base, "meteo_api_cache_requests_total", cache="tile_store", outcome="miss")
        b_tile_hit = _sample_value(base, "meteo_api_cache_requests_total", cache="tile_store", outcome="hit")

        # Direct TileStore.read and TileStore.fetch each count once
        store: TileStore = client.app.state.tiles
        direct_path = store.radar_tile("france", 1700000000, 1, 8, 130, 90)
        assert store.read(direct_path) is None
        assert store.fetch(direct_path, lambda: b"png") == b"png"
        assert store.fetch(direct_path, lambda: b"png2") == b"png"

        mid = client.get("/metrics").text
        assert _sample_value(mid, "meteo_api_cache_requests_total", cache="tile_store", outcome="miss") == b_tile_miss + 2
        assert _sample_value(mid, "meteo_api_cache_requests_total", cache="tile_store", outcome="hit") == b_tile_hit + 1

        # Route `/v1/rain-nowcast/tiles/...?run=...` cold miss counts ONCE, warm hit counts ONCE
        client.app.state.now_collector._run = PiafRun(run=RUN_TIME, steps=[dry, wet, *[dry] * 10])
        client.app.state.now_collector._clock = (RUN_TIME + timedelta(minutes=12)).timestamp
        run_epoch = int(RUN_TIME.timestamp())
        wet_epoch = int((RUN_TIME + timedelta(minutes=10)).timestamp())
        tx, ty, _, _ = piaf_place(*PIAF_PARIS, 8)
        url = f"/v1/rain-nowcast/tiles/{wet_epoch}/8/{tx}/{ty}.png?run={run_epoch}"

        assert client.get(url).status_code == 200
        assert client.get(url).status_code == 200

        after_tiles = client.get("/metrics").text
        assert _sample_value(after_tiles, "meteo_api_cache_requests_total", cache="tile_store", outcome="miss") == b_tile_miss + 3
        assert _sample_value(after_tiles, "meteo_api_cache_requests_total", cache="tile_store", outcome="hit") == b_tile_hit + 2

        # Prerenderer exports duration histogram, mostrecent gauge, and drawn/empty/skipped tile counters
        b_pre_count = _sample_value(after_tiles, "meteo_api_prerender_duration_seconds_count", kind="piaf")
        b_drawn = _sample_value(after_tiles, "meteo_api_prerender_tiles_total", kind="piaf", status="drawn")
        b_empty = _sample_value(after_tiles, "meteo_api_prerender_tiles_total", kind="piaf", status="empty")
        b_skipped = _sample_value(after_tiles, "meteo_api_prerender_tiles_total", kind="piaf", status="skipped")

        prerenderer = Prerenderer(TileStore(tmp_path / "pre_tiles", prerender_max_zoom=4))
        try:
            # Pre-seed 1 existing tile so `skipped` is non-zero
            pre_base = prerenderer.store.piaf_run_dir(run_epoch)
            pre_step = pre_base / str(wet_epoch)
            prerenderer.store.write(prerenderer.store.tile_path(pre_step, 3, 4, 2), b"existing")
            stats = prerenderer.store.prerender(
                pre_base,
                [(pre_step, partial(piaf_tile_png, wet))],
                grid_bounds(wet),
            )
            assert stats is not None
            prerenderer._report("piaf", str(run_epoch), stats)
        finally:
            prerenderer.close()

        after_pre = client.get("/metrics").text
        assert _sample_value(after_pre, "meteo_api_prerender_duration_seconds_count", kind="piaf") == b_pre_count + 1
        assert _sample_value(after_pre, "meteo_api_prerender_last_duration_seconds", kind="piaf") == pytest.approx(stats.seconds)
        drawn_delta = _sample_value(after_pre, "meteo_api_prerender_tiles_total", kind="piaf", status="drawn") - b_drawn
        empty_delta = _sample_value(after_pre, "meteo_api_prerender_tiles_total", kind="piaf", status="empty") - b_empty
        skipped_delta = _sample_value(after_pre, "meteo_api_prerender_tiles_total", kind="piaf", status="skipped") - b_skipped
        assert drawn_delta == stats.written - stats.empty
        assert empty_delta == stats.empty
        assert skipped_delta == stats.tiles - stats.written
        assert drawn_delta + empty_delta + skipped_delta == stats.tiles


def test_multiprocess_aggregation_across_workers(tmp_path: Path) -> None:
    """Verify MultiProcessCollector sums counters/histograms and picks mostrecent gauge without pid labels."""
    multiproc_dir = tmp_path / "multiproc"
    multiproc_dir.mkdir()
    env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(multiproc_dir)}

    worker_code = """
import sys
import time
from app.metrics import (
    HTTP_REQUESTS_TOTAL,
    HTTP_REQUEST_DURATION_SECONDS,
    record_cache_request,
    record_prerender,
    record_quota_429,
    record_quota_grant,
    record_quota_wait,
)

duration = float(sys.argv[1])
HTTP_REQUESTS_TOTAL.labels(method="GET", route="/v1/weather", status="200").inc(2)
HTTP_REQUEST_DURATION_SECONDS.labels(method="GET", route="/v1/weather").observe(0.15)
record_quota_grant("piaf", False)
record_quota_wait("piaf", 1.5)
record_quota_429("pearome", "backend_868500")
record_cache_request("sqlite_cache", "fresh_hit")
record_prerender("piaf", duration, tiles=10, written=8, empty=3)
"""
    subprocess.run([sys.executable, "-c", worker_code, "1.25"], env=env, check=True)
    time.sleep(0.05)
    subprocess.run([sys.executable, "-c", worker_code, "3.75"], env=env, check=True)

    scrape_code = """
from types import SimpleNamespace
from app.metrics import render_metrics

dummy_app = SimpleNamespace(state=SimpleNamespace(quota=None, cache=None))
print(render_metrics(dummy_app).decode("utf-8"), end="")
"""
    proc = subprocess.run([sys.executable, "-c", scrape_code], env=env, capture_output=True, text=True, check=True)
    text = proc.stdout

    assert _sample_value(text, "meteo_api_http_requests_total", method="GET", route="/v1/weather", status="200") == 4.0
    assert _sample_value(text, "meteo_api_http_request_duration_seconds_count", method="GET", route="/v1/weather") == 2.0
    assert _sample_value(text, "meteo_api_http_request_duration_seconds_sum", method="GET", route="/v1/weather") == pytest.approx(0.30)
    assert _sample_value(text, "meteo_api_mf_quota_grants_total", api="piaf", bulk="false") == 2.0
    assert _sample_value(text, "meteo_api_mf_quota_wait_seconds_count", api="piaf") == 2.0
    assert _sample_value(text, "meteo_api_mf_quota_wait_seconds_sum", api="piaf") == pytest.approx(3.0)
    assert _sample_value(text, "meteo_api_mf_429_total", api="pearome", kind="backend_868500") == 2.0
    assert _sample_value(text, "meteo_api_cache_requests_total", cache="sqlite_cache", outcome="fresh_hit") == 2.0
    assert _sample_value(text, "meteo_api_prerender_tiles_total", kind="piaf", status="drawn") == 10.0
    assert _sample_value(text, "meteo_api_prerender_tiles_total", kind="piaf", status="empty") == 6.0
    assert _sample_value(text, "meteo_api_prerender_tiles_total", kind="piaf", status="skipped") == 4.0
    assert _sample_value(text, "meteo_api_prerender_last_duration_seconds", kind="piaf") == pytest.approx(3.75)

    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            assert "pid" not in sample.labels, f"Unexpected pid label in {sample}"
    assert "REGISTRY_DEBUG" not in text
