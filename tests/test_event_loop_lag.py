"""Event loop lag of each worker: `meteo_api_asyncio_event_loop_lag_seconds` (gauge) and `..._histogram_seconds`.

The gateway runs `uvicorn --workers 2`: the gauge keeps the worst lag of the two workers (`max`), the histogram adds them up.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app.config import Settings
from app.main import create_app
from app.metrics import render_metrics, start_event_loop_lag_monitor, stop_event_loop_lag_monitor

GAUGE = "meteo_api_asyncio_event_loop_lag_seconds"
HISTOGRAM = "meteo_api_asyncio_event_loop_lag_histogram_seconds"
BUCKETS = ["0.001", "0.005", "0.01", "0.025", "0.05", "0.1", "0.2", "0.5", "1.0", "+Inf"]


def sample(text: str, name: str, **labels: str) -> float | None:
    for family in text_string_to_metric_families(text):
        for item in family.samples:
            if item.name == name and all(item.labels.get(key) == value for key, value in labels.items()):
                return float(item.value)
    return None


def scrape_in_process() -> str:
    return render_metrics(SimpleNamespace(state=SimpleNamespace(quota=None, cache=None))).decode("utf-8")


async def test_the_sampler_measures_a_blocked_loop_and_stops_cleanly() -> None:
    before = sample(scrape_in_process(), f"{HISTOGRAM}_count") or 0.0
    task = start_event_loop_lag_monitor(interval=0.02)
    await asyncio.sleep(0.1)
    time.sleep(0.15)  # a blocking call: the loop cannot wake the sampler on time
    await asyncio.sleep(0.05)
    await stop_event_loop_lag_monitor(task)
    assert task.done() and not task.cancelled()  # it ends by itself on cancellation: nothing is left pending

    text = scrape_in_process()
    assert (sample(text, f"{HISTOGRAM}_count") or 0.0) > before + 2
    assert (sample(text, f"{HISTOGRAM}_bucket", le="0.1") or 0.0) < (sample(text, f"{HISTOGRAM}_bucket", le="+Inf") or 0.0)  # a tick above 100 ms
    assert sample(text, GAUGE) is not None and sample(text, GAUGE) >= 0.0
    assert [item.labels["le"] for family in text_string_to_metric_families(text) if family.name == HISTOGRAM for item in family.samples if item.name.endswith("_bucket")] == BUCKETS

    count_after_stop = sample(scrape_in_process(), f"{HISTOGRAM}_count")
    await asyncio.sleep(0.1)
    assert sample(scrape_in_process(), f"{HISTOGRAM}_count") == count_after_stop  # no more samples once stopped


def test_each_worker_starts_the_sampler_in_its_lifespan(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    settings = Settings(_env_file=None, METEO_DB_PATH=str(tmp_path / "lag.db"), OPEN_METEO_BASE_URL="http://open-meteo.local:8080")
    app = create_app(settings=settings, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with TestClient(app) as client:
        task = client.app.state.event_loop_lag_task
        assert not task.done()  # running while the application serves
        body = client.get("/metrics").text
        assert GAUGE in body and f"{HISTOGRAM}_bucket" in body
    assert task.done()  # stopped at shutdown


def test_multiprocess_gauge_keeps_the_worst_worker_and_the_histogram_adds_up(tmp_path: Path) -> None:
    multiproc_dir = tmp_path / "multiproc"
    multiproc_dir.mkdir()
    env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": str(multiproc_dir)}

    worker_code = """
import sys
from app.metrics import EVENT_LOOP_LAG_HISTOGRAM_SECONDS, EVENT_LOOP_LAG_SECONDS

lag = float(sys.argv[1])
EVENT_LOOP_LAG_SECONDS.set(lag)
EVENT_LOOP_LAG_HISTOGRAM_SECONDS.observe(lag)
"""
    # The first worker has the larger lag and writes first; the second one (the latest) has the smaller one.
    subprocess.run([sys.executable, "-c", worker_code, "0.2"], env=env, check=True)
    time.sleep(0.05)
    subprocess.run([sys.executable, "-c", worker_code, "0.05"], env=env, check=True)

    # The mode of the gauge is in the name of its files: one `max` file per worker, none of another mode.
    assert len(list(multiproc_dir.glob("gauge_max_*.db"))) == 2 and len(list(multiproc_dir.glob("gauge_*.db"))) == 2

    scrape_code = """
from types import SimpleNamespace
from app.metrics import render_metrics

print(render_metrics(SimpleNamespace(state=SimpleNamespace(quota=None, cache=None))).decode("utf-8"), end="")
"""
    text = subprocess.run([sys.executable, "-c", scrape_code], env=env, capture_output=True, text=True, check=True).stdout

    assert sample(text, GAUGE) == 0.2  # the worst of the two, not the latest (0.05), not the sum
    assert sample(text, f"{HISTOGRAM}_count") == 2.0 and abs(sample(text, f"{HISTOGRAM}_sum") - 0.25) < 1e-9  # type: ignore[operator]
    assert sample(text, f"{HISTOGRAM}_bucket", le="0.05") == 1.0 and sample(text, f"{HISTOGRAM}_bucket", le="0.2") == 2.0
    for family in text_string_to_metric_families(text):
        for item in family.samples:
            assert "pid" not in item.labels, f"Unexpected pid label in {item}"
