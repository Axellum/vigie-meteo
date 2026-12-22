"""Pluie de la demi-heure aux Antilles : mouvement des averses, prolongation, images gardées, collecteur et route.

Les averses sont synthétiques : un semis de cellules qui avance vers l'ouest à 30 km/h (l'alizé des relevés du 28/11/2026
venait de l'est-nord-est), comme l'essai hors réseau du banc.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.collectors.radar import RadarCollector, RadarStore
from app.config import Settings
from app.main import create_app
from app.radar_grid import ANTILLES, METROPOLE, NODATA, UNDETECT
from app.radar_nowcast import (
    FRESH_WITHIN_S,
    ISLANDS,
    KEEP_S,
    MIN_MM_H,
    NowcastStore,
    OutsideError,
    mean_blurred,
    pixel,
    speed_and_origin,
    window_of,
)
from tests.radar_h5 import PROJDEFS, make_h5

MARTINIQUE = (14.6, -61.0)
SAINTE_ANNE = (14.44, -60.88)
POINTE_A_PITRE = (16.24, -61.53)
SPEED_PX_MIN = 1.0  # 30 km/h = 0,5 km par minute = 1 pixel de 500 m par minute
MM_H = 5.0


def acrr(mm_h: float) -> int:
    """La valeur ACRR (0,01 mm en 5 min) d'une intensité en mm/h."""
    return round(mm_h / 12.0 / 0.01)


def showers(t_min: float, point_cell: bool = True, mm_h: float = MM_H, speed: float = SPEED_PX_MIN) -> np.ndarray:
    """L'image ANTILLES entière à t_min minutes : des cellules rondes autour de la Martinique, décalées vers l'ouest de
    `speed` pixels par minute ; avec `point_cell`, une cellule de rayon 6 px à 15 px à l'est du point MARTINIQUE à t = 0."""
    data = np.zeros((ANTILLES.rows, ANTILLES.cols), dtype=np.uint16)
    rng = np.random.default_rng(7)
    r0, c0 = pixel(ANTILLES, *MARTINIQUE)
    cells = [(r0 + rng.uniform(-200, 200), c0 + rng.uniform(-200, 200), rng.uniform(8, 16)) for _ in range(30)]
    # loin du point : les cellules du semis ne passent jamais dessus pendant 30 min
    cells = [(r, c, rad) for r, c, rad in cells if abs(r - r0) > 40 or abs(c - c0) > 80]
    if point_cell:
        cells.append((r0, c0 + 15, 6.0))
    rows, cols = np.ogrid[: ANTILLES.rows, : ANTILLES.cols]
    for r, c, rad in cells:
        c = c - speed * t_min
        r_lo, r_hi = int(max(0, r - rad - 1)), int(min(ANTILLES.rows, r + rad + 2))
        c_lo, c_hi = int(max(0, c - rad - 1)), int(min(ANTILLES.cols, c + rad + 2))
        sub_r, sub_c = rows[r_lo:r_hi], cols[:, c_lo:c_hi]
        inside = (sub_r - r) ** 2 + (sub_c - c) ** 2 <= rad**2
        data[r_lo:r_hi, c_lo:c_hi][inside] = acrr(mm_h)
    return data


def fill(store: NowcastStore, t0: int, **kwargs) -> int:
    """Les images de t0 - 30 min à t0, toutes les 5 min, ajoutées dans l'ordre ; rend t0."""
    for k in range(-6, 1):
        store.add(t0 + 300 * k, showers(5 * k, **kwargs), now=t0 + 300 * k + 150)
    return t0


T0 = int(datetime(2026, 11, 28, 19, 15, tzinfo=UTC).timestamp())  # un pas de 5 min


# ------------------------------------------------------------------------------------------------ fenêtre et îles


def test_the_window_holds_both_islands_with_room_for_their_square() -> None:
    r0, r1, c0, c1 = window_of(ANTILLES, ISLANDS["antilles"])
    assert (r1 - r0) % 2 == 0 and (c1 - c0) % 2 == 0
    for island in ISLANDS["antilles"]:
        r, c = pixel(ANTILLES, *island.centre)
        assert r0 + 256 <= r <= r1 - 256 and c0 + 256 <= c <= c1 - 256  # 128 km du carré + 32 km de marge, en px de 500 m
    # la fenêtre en mm tient en moins de 2 Mo avant compression
    assert (r1 - r0) * (c1 - c0) * 2 < 2_000_000


def test_only_the_islands_of_the_bench_are_served(tmp_path: Path) -> None:
    store = NowcastStore(tmp_path)
    assert store.island_of(*SAINTE_ANNE).name == "martinique"
    assert store.island_of(*POINTE_A_PITRE).name == "guadeloupe"
    assert store.island_of(15.87, -61.6).name == "guadeloupe"  # les Saintes
    for far in ((17.9, -62.85), (15.3, -61.37), (48.85, 2.35)):  # Saint-Barthélemy, la Dominique, Paris
        with pytest.raises(OutsideError):
            store.island_of(*far)


# ------------------------------------------------------------------------------------------------ mouvement et prolongation


def test_the_motion_of_moving_showers_is_measured_and_the_rain_arrives_on_time(tmp_path: Path) -> None:
    store = NowcastStore(tmp_path)
    fill(store, T0)
    moved = store.motion(T0)
    assert moved["martinique"]["state"] == "measured"
    speed, origin = speed_and_origin(moved["martinique"]["vec"])
    assert speed == pytest.approx(30.0, rel=0.1) and origin == pytest.approx(90.0, abs=8)  # de l'est
    point = store.forecast(*MARTINIQUE, now=T0 + 180)
    assert point is not None and point.island == "martinique" and point.radar_epoch == T0 and point.state == "measured"
    # la cellule (rayon 3 km) est à 7,5 km à l'est et avance de 2,5 km en 5 min : sur le point de +10 à +20 min environ
    dry, wet = 0.0, [r for r in point.rates_mm_h[1:4]]
    assert point.rates_mm_h[0] == dry and point.rates_mm_h[4] == dry and point.rates_mm_h[5] == dry
    assert all(r is not None and r >= 1.0 for r in wet)
    assert max(wet) == pytest.approx(MM_H, rel=0.05)


def test_a_dry_island_measures_nothing_and_forecasts_dry(tmp_path: Path) -> None:
    store = NowcastStore(tmp_path)
    for k in range(-6, 1):
        store.add(T0 + 300 * k, np.zeros((ANTILLES.rows, ANTILLES.cols), dtype=np.uint16), now=T0 + 300 * k)
    assert store.motion(T0)["guadeloupe"]["state"] == "none"
    point = store.forecast(*POINTE_A_PITRE, now=T0 + 60)
    assert point is not None and point.rates_mm_h == [0.0] * 6 and point.state == "none"


def test_a_measure_is_kept_for_30_min_when_the_showers_go_away(tmp_path: Path) -> None:
    store = NowcastStore(tmp_path)
    fill(store, T0)
    dry = np.zeros((ANTILLES.rows, ANTILLES.cols), dtype=np.uint16)
    store.add(T0 + 300, dry, now=T0 + 450)
    kept = store.motion(T0 + 300)["martinique"]
    assert kept["state"] == "kept" and kept["t"] == T0 and speed_and_origin(kept["vec"])[0] == pytest.approx(30.0, rel=0.1)
    for k in range(2, 8):
        store.add(T0 + 300 * k, dry, now=T0 + 300 * k + 150)
    assert store.motion(T0 + 300 * 7)["martinique"]["state"] == "none"  # 35 min après la dernière mesure


def test_light_rain_under_the_threshold_is_dry(tmp_path: Path) -> None:
    store = NowcastStore(tmp_path)
    fill(store, T0, mm_h=0.3)
    point = store.forecast(*MARTINIQUE, now=T0 + 60)
    assert point is not None and point.rates_mm_h == [0.0] * 6
    assert MIN_MM_H == 0.5


def test_no_radar_coverage_is_unknown_not_dry(tmp_path: Path) -> None:
    store = NowcastStore(tmp_path)
    data = showers(0)
    r, c = pixel(ANTILLES, *SAINTE_ANNE)
    data[int(r) - 40 : int(r) + 40, int(c) - 40 : int(c) + 40] = NODATA
    store.add(T0, data, now=T0)
    point = store.forecast(*SAINTE_ANNE, now=T0 + 60)
    assert point is not None and point.rates_mm_h == [None] * 6


def test_the_blur_widens_with_time_and_is_off_by_default(tmp_path: Path) -> None:
    plain, blurred = NowcastStore(tmp_path / "a"), NowcastStore(tmp_path / "b", blur=True)
    assert plain.blur is False and Settings().radar_nowcast_blur is False
    fill(plain, T0)
    fill(blurred, T0)
    sharp = plain.forecast(*MARTINIQUE, now=T0 + 60).rates_mm_h
    soft = blurred.forecast(*MARTINIQUE, now=T0 + 60).rates_mm_h
    assert len(soft) == len(sharp) == 6
    assert max(sharp) == pytest.approx(MM_H, abs=0.1)
    assert 0.5 <= max(soft) < max(sharp)  # a cell 6 km wide spreads over the disc


def test_the_blurred_mean_keeps_a_flat_rain_and_the_limits_of_the_coverage() -> None:
    flat = np.full((200, 200), acrr(6.0), dtype=np.uint16)
    assert mean_blurred(flat, 100.2, 99.7, 1.0) == mean_blurred(flat, 100.2, 99.7, 4.0) == pytest.approx(6.0, abs=0.01)
    assert mean_blurred(flat, -1.0, 50.0, 2.0) is None
    assert mean_blurred(flat, 1.0, 1.0, 4.0) is None  # a corner: three quarters of the disc are out of the window
    hole = flat.copy()
    hole[:, :104] = NODATA
    assert mean_blurred(hole, 100.0, 100.0, 4.0) is None  # less than half
    assert mean_blurred(hole, 100.0, 110.0, 4.0) == pytest.approx(6.0, abs=0.01)  # the holes are not dry pixels
    hole[:, 104:] = UNDETECT
    assert mean_blurred(hole, 100.0, 110.0, 4.0) == 0.0


def test_an_old_image_forecasts_nothing(tmp_path: Path) -> None:
    store = NowcastStore(tmp_path)
    fill(store, T0)
    assert store.forecast(*MARTINIQUE, now=T0 + FRESH_WITHIN_S + 1) is None
    with pytest.raises(OutsideError):
        store.forecast(48.85, 2.35, now=T0)


def test_another_process_reads_the_same_forecast_from_disk(tmp_path: Path) -> None:
    writer = NowcastStore(tmp_path)
    fill(writer, T0)
    reader = NowcastStore(tmp_path)
    assert reader.forecast(*MARTINIQUE, now=T0 + 60) == writer.forecast(*MARTINIQUE, now=T0 + 60)


def test_old_images_are_purged(tmp_path: Path) -> None:
    store = NowcastStore(tmp_path)
    fill(store, T0)
    assert len(store.epochs()) == 7
    store.purge(T0 + KEEP_S - 30 * 60 + 1)  # tout ce qui précède t0 - 30 min (moins une seconde) part
    assert store.epochs()[0] == T0 - 1500
    store.purge(T0 + KEEP_S + 1)
    assert store.epochs() == []
    assert not list(tmp_path.glob("*.motion.json"))


# ------------------------------------------------------------------------------------------------ collecteur


def doc(stamp: str) -> dict:
    return {"links": [{"href": "https://example/produit?maille=500", "validity_time": stamp}]}


def collector_of(tmp_path: Path, area=ANTILLES, nowcast: NowcastStore | None = None) -> RadarCollector:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/produit"):
            return httpx.Response(200, content=make_h5(showers(0), ("20261128", "191500"), PROJDEFS["antilles"], area=area))
        return httpx.Response(200, json=doc("2026-11-28T19:15:00Z"))

    settings = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="secret-mf-token-123")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return RadarCollector(client, RadarStore(tmp_path / "antilles", 3600, area=area), settings, area, nowcast)


async def test_the_collector_keeps_the_millimetres_of_the_islands(tmp_path: Path) -> None:
    nowcast = NowcastStore(tmp_path / "antilles" / "nowcast")
    collector = collector_of(tmp_path, nowcast=nowcast)
    assert await collector.refresh(now=T0 + 150) is True
    assert collector.store.epochs() == [T0] and nowcast.epochs() == [T0]
    assert nowcast.motion(T0)["martinique"]["state"] == "none"  # une seule image : rien à comparer encore
    assert collector.nowcast_error is None


async def test_a_failing_nowcast_never_costs_the_radar_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nowcast = NowcastStore(tmp_path / "antilles" / "nowcast")

    def boom(*args, **kwargs):
        raise RuntimeError("panne")

    monkeypatch.setattr(nowcast, "add", boom)
    collector = collector_of(tmp_path, nowcast=nowcast)
    assert await collector.refresh(now=T0 + 150) is True
    assert collector.store.epochs() == [T0] and "panne" in (collector.nowcast_error or "")


# ------------------------------------------------------------------------------------------------ route


def api_client(tmp_path: Path, **env: str) -> TestClient:
    settings = Settings(METEO_DB_PATH=str(tmp_path / "api.db"), METEOFRANCE_API_KEY="secret-mf-token-123", **env)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    return TestClient(create_app(settings=settings, http_client=client))


def test_the_route_serves_30_minutes_in_steps_of_5(tmp_path: Path) -> None:
    t0 = int(time.time()) // 300 * 300 - 300
    with api_client(tmp_path) as client:
        assert client.get("/v1/radar/antilles/nowcast?lat=14.6&lon=-61.0").status_code == 503  # rien de téléchargé
        fill(client.app.state.radar_nowcasts["antilles"], t0)
        r = client.get(f"/v1/radar/antilles/nowcast?lat={MARTINIQUE[0]}&lon={MARTINIQUE[1]}")
        assert r.status_code == 200 and "max-age=60" in r.headers["cache-control"]
        body = r.json()
        assert body["island"] == "martinique" and body["interval_minutes"] == 5 and body["horizon_minutes"] == 30
        assert body["min_mm_h"] == 0.5 and len(body["steps"]) == 6
        assert body["steps"][0]["start"] == body["radar_time"]
        assert body["steps"][-1]["end"].startswith(time.strftime("%Y-%m-%dT%H:%M", time.gmtime(t0 + 1800)))
        assert body["steps"][0]["mm_h"] == 0.0 and body["steps"][2]["mm_h"] >= 1.0
        assert body["motion"]["state"] == "measured" and body["motion"]["speed_kmh"] == pytest.approx(30, rel=0.1)
        assert body["source_model"] == "vigie-radar-extrapolation"
        assert "Météo-France" in body["attribution"] and "Vigie" in body["attribution"]
        assert client.get("/v1/radar/antilles/nowcast?lat=48.85&lon=2.35").status_code == 404
        assert client.get("/v1/radar/reunion/nowcast?lat=-21.1&lon=55.5").status_code == 404
        assert client.get("/v1/radar/france/nowcast?lat=48.85&lon=2.35").status_code == 404
        assert client.get("/v1/radar/antilles/nowcast?lat=14.6").status_code == 422
        health = client.get("/v1/health").json()["sources"]
        assert health["vigie-radar-nowcast-antilles"]["status"] == "fresh"
        assert "vigie-radar-nowcast-france" not in health


def test_the_nowcast_can_be_switched_off(tmp_path: Path) -> None:
    with api_client(tmp_path, METEO_RADAR_NOWCAST_AREAS="") as client:
        assert client.app.state.radar_nowcasts == {}
        assert client.app.state.radars["antilles"].nowcast is None
        assert client.get("/v1/radar/antilles/nowcast?lat=14.6&lon=-61.0").status_code == 404
        assert "vigie-radar-nowcast-antilles" not in client.get("/v1/health").json()["sources"]
    assert METROPOLE.slug not in ISLANDS
