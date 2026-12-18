"""Zero-PII Prometheus metrics for `meteo-france-api` (single-process and `--workers 2` multiprocess)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.multiprocess import MultiProcessCollector
from starlette.types import ASGIApp, Message, Receive, Scope, Send

APP_REGISTRY = CollectorRegistry()

# The event loop lag is sampled every half second by each worker (`start_event_loop_lag_monitor`, started by the lifespan).
EVENT_LOOP_LAG_INTERVAL_S = 0.5

HTTP_REQUESTS_TOTAL = Counter(
    "meteo_api_http_requests_total",
    "Total HTTP requests served by meteo-france-api",
    ("method", "route", "status"),
    registry=APP_REGISTRY,
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "meteo_api_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ("method", "route"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    registry=APP_REGISTRY,
)

MF_QUOTA_GRANTS_TOTAL = Counter(
    "meteo_api_mf_quota_grants_total",
    "Météo-France portal quota slots granted",
    ("api", "bulk"),
    registry=APP_REGISTRY,
)

MF_QUOTA_WAIT_SECONDS = Histogram(
    "meteo_api_mf_quota_wait_seconds",
    "Time spent waiting for a Météo-France quota slot in SharedQuota.acquire()",
    ("api",),
    buckets=(0.0, 0.05, 0.25, 1.0, 5.0, 15.0, 30.0, 60.0),
    registry=APP_REGISTRY,
)

MF_429_TOTAL = Counter(
    "meteo_api_mf_429_total",
    "HTTP 429 responses received from Météo-France",
    ("api", "kind"),
    registry=APP_REGISTRY,
)

CACHE_REQUESTS_TOTAL = Counter(
    "meteo_api_cache_requests_total",
    "Cache lookup outcomes across sqlite_cache, sqlite_ready, and tile_store",
    ("cache", "outcome"),
    registry=APP_REGISTRY,
)

PRERENDER_DURATION_SECONDS = Histogram(
    "meteo_api_prerender_duration_seconds",
    "Tile prerender job duration in seconds",
    ("kind",),
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
    registry=APP_REGISTRY,
)

PRERENDER_LAST_DURATION_SECONDS = Gauge(
    "meteo_api_prerender_last_duration_seconds",
    "Duration in seconds of the most recent tile prerender job",
    ("kind",),
    multiprocess_mode="mostrecent",
    registry=APP_REGISTRY,
)

PRERENDER_TILES_TOTAL = Counter(
    "meteo_api_prerender_tiles_total",
    "Tiles processed by background prerender jobs",
    ("kind", "status"),
    registry=APP_REGISTRY,
)


# `uvicorn --workers 2` runs two event loops: the gauge keeps the worst lag of the latest sample of each worker (`max`, without a `pid`
# label), the histogram adds up the ticks of both. Same names as `vigie_api_asyncio_event_loop_lag_*` in vigie-api, with this prefix.
EVENT_LOOP_LAG_SECONDS = Gauge(
    "meteo_api_asyncio_event_loop_lag_seconds",
    "Latest measured asyncio event loop scheduling lag in seconds (worst of the workers)",
    multiprocess_mode="max",
    registry=APP_REGISTRY,
)

EVENT_LOOP_LAG_HISTOGRAM_SECONDS = Histogram(
    "meteo_api_asyncio_event_loop_lag_histogram_seconds",
    "Distribution of asyncio event loop scheduling lag ticks in seconds (all workers)",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0),
    registry=APP_REGISTRY,
)


def record_quota_grant(api: str, bulk: bool) -> None:
    """Increment the granted quota counter for a portal API."""
    MF_QUOTA_GRANTS_TOTAL.labels(api=api or "unknown", bulk="true" if bulk else "false").inc()


def record_quota_wait(api: str, seconds: float) -> None:
    """Observe wait duration spent acquiring a portal quota slot."""
    MF_QUOTA_WAIT_SECONDS.labels(api=api or "unknown").observe(max(0.0, seconds))


def record_quota_429(api: str, kind: str) -> None:
    """Increment the Météo-France 429 counter split by refusal kind."""
    MF_429_TOTAL.labels(api=api or "unknown", kind=kind).inc()


def record_cache_request(cache: str, outcome: str) -> None:
    """Increment cache outcome counter (`sqlite_cache`, `sqlite_ready`, `tile_store`)."""
    CACHE_REQUESTS_TOTAL.labels(cache=cache, outcome=outcome).inc()


def record_prerender(kind: str, seconds: float, tiles: int, written: int, empty: int) -> None:
    """Record tile prerender duration and per-status tile counts."""
    duration = max(0.0, seconds)
    PRERENDER_DURATION_SECONDS.labels(kind=kind).observe(duration)
    PRERENDER_LAST_DURATION_SECONDS.labels(kind=kind).set(duration)
    drawn = max(0, written - empty)
    empty_count = max(0, empty)
    skipped = max(0, tiles - written)
    PRERENDER_TILES_TOTAL.labels(kind=kind, status="drawn").inc(drawn)
    PRERENDER_TILES_TOTAL.labels(kind=kind, status="empty").inc(empty_count)
    PRERENDER_TILES_TOTAL.labels(kind=kind, status="skipped").inc(skipped)


async def _event_loop_lag_loop(interval: float = EVENT_LOOP_LAG_INTERVAL_S) -> None:
    """Sleep `interval`, then record how late the loop woke this task up (the time the loop spent on something else)."""
    try:
        while True:
            expected = time.monotonic() + interval
            await asyncio.sleep(interval)
            lag = max(0.0, time.monotonic() - expected)
            EVENT_LOOP_LAG_SECONDS.set(lag)
            EVENT_LOOP_LAG_HISTOGRAM_SECONDS.observe(lag)
    except asyncio.CancelledError:
        return


def start_event_loop_lag_monitor(interval: float = EVENT_LOOP_LAG_INTERVAL_S) -> asyncio.Task[None]:
    """Start the sampler of the running event loop (one per worker process: call it from the lifespan of each)."""
    return asyncio.create_task(_event_loop_lag_loop(interval), name="event-loop-lag-monitor")


async def stop_event_loop_lag_monitor(task: asyncio.Task[None] | None) -> None:
    """Stop a sampler started by `start_event_loop_lag_monitor` and wait until it has ended."""
    if task is None:
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def _sqlite_bytes(db_path: str) -> int:
    total = 0
    for suffix in ("", "-wal"):
        path = Path(f"{db_path}{suffix}")
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return total


class RuntimeStatsCollector:
    """Scrape-time collector for shared SQLite quota state and SQLite database sizes."""

    def __init__(self, app: FastAPI) -> None:
        self._app = app

    def collect(self) -> Iterator[Metric]:
        state = getattr(self._app, "state", None)
        quota = getattr(state, "quota", None) if state is not None else None
        if quota is not None:
            stats = quota.snapshot_stats()

            limit_gauge = GaugeMetricFamily(
                "meteo_api_mf_quota_limit",
                "Configured Météo-France sliding-window request limit",
            )
            limit_gauge.add_metric([], float(stats["limit"]))
            yield limit_gauge

            reserve_gauge = GaugeMetricFamily(
                "meteo_api_mf_quota_reserve",
                "Slots reserved for interactive (non-bulk) Météo-France requests",
            )
            reserve_gauge.add_metric([], float(stats["reserve"]))
            yield reserve_gauge

            window_gauge = GaugeMetricFamily(
                "meteo_api_mf_quota_window_requests",
                "Météo-France requests recorded in the current sliding window",
                labels=["api"],
            )
            for api, count in sorted(stats["by_api"].items()):
                window_gauge.add_metric([api], float(count))
            window_gauge.add_metric(["all"], float(stats["total"]))
            yield window_gauge

            ratio_gauge = GaugeMetricFamily(
                "meteo_api_mf_quota_ratio",
                "Ratio of sliding-window requests to configured quota limit",
            )
            limit_val = float(stats["limit"])
            ratio_gauge.add_metric([], float(stats["total"]) / limit_val if limit_val > 0 else 0.0)
            yield ratio_gauge

            blocked_gauge = GaugeMetricFamily(
                "meteo_api_mf_quota_blocked",
                "Whether a Météo-France API is currently in 429 cooldown (1=blocked, 0=open)",
                labels=["api"],
            )
            for api in sorted(set(stats["blocked"]) | set(stats["by_api"])):
                blocked_gauge.add_metric([api], 1.0 if stats["blocked"].get(api, False) else 0.0)
            yield blocked_gauge

        db_gauge = GaugeMetricFamily(
            "meteo_api_sqlite_database_bytes",
            "Size in bytes of SQLite database files including WAL",
            labels=["db"],
        )
        cache = getattr(state, "cache", None) if state is not None else None
        cache_path = getattr(cache, "_db_path", None)
        if cache_path and cache_path != ":memory:":
            db_gauge.add_metric(["meteo_cache"], float(_sqlite_bytes(cache_path)))
        quota_path = getattr(quota, "_db_path", None) if quota is not None else None
        if quota_path and quota_path != ":memory:":
            db_gauge.add_metric(["meteofrance_quota"], float(_sqlite_bytes(quota_path)))
        if db_gauge.samples:
            yield db_gauge


class _CompositeCollector:
    def __init__(self, *collectors: Any) -> None:
        self._collectors = collectors

    def collect(self) -> Iterator[Metric]:
        for collector in self._collectors:
            yield from collector.collect()


def render_metrics(app: FastAPI) -> bytes:
    """Serialize Prometheus exposition bytes in single-process or multiprocess mode."""
    multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if multiproc_dir:
        registry = CollectorRegistry()
        MultiProcessCollector(registry)
        registry.register(RuntimeStatsCollector(app))
        return generate_latest(registry)
    return generate_latest(_CompositeCollector(APP_REGISTRY, RuntimeStatsCollector(app)))


class MetricsMiddleware:
    """Pure ASGI middleware recording HTTP counts and latencies using FastAPI route templates."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "UNKNOWN")).upper()
        status_code = 500
        started = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            elapsed = max(0.0, time.perf_counter() - started)
            route_obj = scope.get("route")
            route = getattr(route_obj, "path", None) or "__unmatched__"
            HTTP_REQUESTS_TOTAL.labels(method=method, route=route, status=str(status_code)).inc()
            HTTP_REQUEST_DURATION_SECONDS.labels(method=method, route=route).observe(elapsed)


__all__ = [
    "APP_REGISTRY",
    "CACHE_REQUESTS_TOTAL",
    "CONTENT_TYPE_LATEST",
    "EVENT_LOOP_LAG_HISTOGRAM_SECONDS",
    "EVENT_LOOP_LAG_SECONDS",
    "HTTP_REQUESTS_TOTAL",
    "HTTP_REQUEST_DURATION_SECONDS",
    "MF_429_TOTAL",
    "MF_QUOTA_GRANTS_TOTAL",
    "MF_QUOTA_WAIT_SECONDS",
    "PRERENDER_DURATION_SECONDS",
    "PRERENDER_LAST_DURATION_SECONDS",
    "PRERENDER_TILES_TOTAL",
    "MetricsMiddleware",
    "RuntimeStatsCollector",
    "record_cache_request",
    "record_prerender",
    "record_quota_429",
    "record_quota_grant",
    "record_quota_wait",
    "render_metrics",
    "start_event_loop_lag_monitor",
    "stop_event_loop_lag_monitor",
]
