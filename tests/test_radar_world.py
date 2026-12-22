"""Radar hors de France : projection et lecture du composite OPERA, image de GeoMet, collecteurs et routes.

La projection est comparée aux quatre coins du vrai composite du 30/11/2026 ; les seuils et les couleurs sont ceux relevés ce
jour-là (voir `app/radar_world.py`).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import imagecodecs
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.collectors.radar import RadarStore
from app.collectors.radar_world import GeoMetCollector, OperaCollector, geomet_latest, opera_latest
from app.config import Settings
from app.main import create_app
from app.radar_grid import TILE, RadarFrame, pool_factor, tile_png
from app.radar_scale import CLASS_START, CODE_TO_CLASS
from app.radar_world import (
    DBZ_LEVELS,
    EUROPE,
    GEOMET_COLORS,
    MIN_DBZ,
    NA_BBOX_3857,
    NA_COLS,
    NA_ROWS,
    NORTH_AMERICA,
    WORLD_AREAS,
    decode_geomet,
    decode_opera,
    encode_dbzh,
    laea,
    mm_h_from_dbzh,
)
from tests.radar_h5 import make_opera_h5
from tests.test_radar import place_in_tile, read_png

END = datetime(2026, 11, 30, 9, 35, tzinfo=UTC)
EPOCH = int(END.timestamp())
CITIES = {"Madrid": (40.4168, -3.7038), "Vienne": (48.2082, 16.3738), "Rome": (41.9028, 12.4964)}
MONTREAL = (45.5017, -73.5673)


def opera_frame_with_rain_at(points: list[tuple[float, float]], cls: int = 5, half: int = 4) -> RadarFrame:
    classes = np.zeros((EUROPE.rows, EUROPE.cols), dtype=np.uint8)
    for lat, lon in points:
        x, y = EUROPE.project(lat, lon)
        col, row = int(x // EUROPE.pixel_m), int((EUROPE.top_m - y) // EUROPE.pixel_m)
        classes[row - half : row + half + 1, col - half : col + half + 1] = cls
    return RadarFrame(end=END, classes=classes, area=EUROPE)


def opera_data_with(points: list[tuple[float, float]], dbz: float, half: int = 4) -> np.ndarray:
    data = np.full((EUROPE.rows, EUROPE.cols), -8888000.0, dtype=np.float32)
    data[:300] = -9999000.0  # une bande hors couverture, comme le nord de l'Atlantique du vrai fichier
    for lat, lon in points:
        x, y = laea(lat, lon)
        col, row = int(x // 1000), int(-y // 1000)
        data[row - half : row + half + 1, col - half : col + half + 1] = dbz
    return data


# ------------------------------------------------------------------------------------------------ OPERA : projection, classes


def test_laea_reproduces_the_four_corners_of_the_real_file() -> None:
    corners = {  # `where` du composite du 30/11/2026 : (lat, lon) -> (x, y) attendus en mètres
        (31.7462153182675, -10.4345768386404): (0.0, -4400000.0),
        (67.0228327624372, -39.5357864125034): (0.0, 0.0),
        (67.6210371071631, 57.8119647501499): (3800000.0, 0.0),
        (31.987650276733, 29.421038635578): (3800000.0, -4400000.0),
    }
    for (lat, lon), (x, y) in corners.items():
        px, py = laea(lat, lon)
        assert abs(px - x) < 0.01 and abs(py - y) < 0.01
        gx, gy = EUROPE.project(lat, lon)
        assert abs(gx - x) < 0.01 and abs(gy - (y + EUROPE.top_m)) < 0.01


def test_every_city_asked_is_inside_the_grid_and_its_box() -> None:
    west, south, east, north = EUROPE.bounds
    for lat, lon in [*CITIES.values(), (51.5, -0.1), (59.9, 10.7), (37.98, 23.73), (64.1, -21.9)]:
        x, y = EUROPE.project(lat, lon)
        assert 0 <= x < EUROPE.cols * 1000 and 0 <= y < EUROPE.top_m
        assert west <= lon <= east and south <= lat <= north


def test_classes_follow_marshall_palmer_above_the_floor() -> None:
    assert [round(v, 1) for v in DBZ_LEVELS[CLASS_START[1:] - 1]] == [7.0, 18.2, 23.0, 27.8, 32.6, 37.5, 42.3, 47.1, 51.9]
    values = np.array([-9999000.0, -8888000.0, np.nan, 14.9, MIN_DBZ, 18.3, 23.1, 51.9, 60.0])
    assert CODE_TO_CLASS[encode_dbzh(values)].tolist() == [0, 0, 0, 0, 1, 2, 3, 8, 9]


def test_rain_rate_of_a_reflectivity() -> None:
    rate = mm_h_from_dbzh(np.array([23.0103, 14.0, -8888000.0]))
    assert abs(rate[0] - 1.0) < 1e-3 and rate[1] == 0 and rate[2] == 0


def test_decode_reads_the_composite_and_puts_the_rain_at_the_cities() -> None:
    frame = decode_opera(make_opera_h5(opera_data_with(list(CITIES.values()), dbz=33.0)))
    assert frame.end == END and frame.area is EUROPE and frame.classes.shape == (4400, 3800)
    assert set(np.unique(frame.classes).tolist()) == {0, 5}
    for lat, lon in CITIES.values():
        for zoom in (4, 6, 8):
            x, y, px, py = place_in_tile(lat, lon, zoom)
            assert read_png(tile_png(frame, zoom, x, y))[py, px] == 5


@pytest.mark.parametrize(
    "change",
    [
        {"projdef": b"+proj=stere +lat_0=90 +lon_0=0 +lat_ts=45 +ellps=WGS84"},
        {"projdef": b"+proj=laea +lat_0=52.0 +lon_0=10.0 +x_0=1950000.0 +y_0=-2100000.0 +ellps=WGS84"},
        {"quantity": b"RATE"},
        {"shape": (2200, 1900)},
    ],
)
def test_decode_refuses_another_file(change: dict) -> None:
    with pytest.raises(ValueError):
        decode_opera(make_opera_h5(**change))
    with pytest.raises(ValueError):
        decode_opera(b"not a file")


def test_pool_factor_of_a_one_kilometre_grid() -> None:
    assert [pool_factor(z, EUROPE.ref_lat, EUROPE.pixel_m) for z in (3, 4, 5, 6, 7, 10)] == [8, 4, 2, 1, 1, 1]
    # Les mosaïques de Météo-France (500 m) ne changent pas.
    assert [pool_factor(z) for z in (3, 4, 5, 6, 7, 8)] == [8, 8, 4, 2, 1, 1]


@pytest.mark.parametrize("zoom", [6, 7, 8, 10])
def test_opera_one_kilometre_grid_interpolates_bilinearly_from_zoom_6(zoom: int) -> None:
    classes = np.zeros((EUROPE.rows, EUROPE.cols), dtype=np.uint8)
    x, y = EUROPE.project(*CITIES["Rome"])
    col, row = int(x // EUROPE.pixel_m), int((EUROPE.top_m - y) // EUROPE.pixel_m)
    classes[row - 10 : row + 11, col : col + 12] = 7
    frame = RadarFrame(end=END, classes=classes, area=EUROPE)
    tx, ty, _, _ = place_in_tile(*CITIES["Rome"], zoom)
    image = read_png(tile_png(frame, zoom, tx, ty))
    unique = set(np.unique(image).tolist())
    assert 7 in unique and max(unique) == 7
    assert unique & {1, 2, 3, 4, 5, 6}, f"OPERA, z={zoom} : {unique}"


def test_opera_interpolates_only_where_the_image_is_not_reduced() -> None:
    # Des classes intermédiaires seulement aux zooms où l'image d'OPERA (1 km) n'est pas réduite : z >= 6.
    classes = np.zeros((EUROPE.rows, EUROPE.cols), dtype=np.uint8)
    x, y = EUROPE.project(*CITIES["Rome"])
    col, row = int(x // EUROPE.pixel_m), int((EUROPE.top_m - y) // EUROPE.pixel_m)
    classes[row - 10 : row + 11, col : col + 12] = 7
    frame = RadarFrame(end=END, classes=classes, area=EUROPE)
    smoothed = set()
    for zoom in range(3, 11):
        tx, ty, _, _ = place_in_tile(*CITIES["Rome"], zoom)
        unique = set(np.unique(read_png(tile_png(frame, zoom, tx, ty))).tolist())
        assert 7 in unique, f"z={zoom} : {unique}"
        if unique & {1, 2, 3, 4, 5, 6}:
            smoothed.add(zoom)
    assert smoothed == {z for z in range(3, 11) if pool_factor(z, EUROPE.ref_lat, EUROPE.pixel_m) == 1} == set(range(6, 11))


def test_tile_far_from_the_rain_or_outside_the_grid_is_transparent() -> None:
    frame = opera_frame_with_rain_at([CITIES["Rome"]])
    x, y, _, _ = place_in_tile(*CITIES["Madrid"], 7)
    assert not read_png(tile_png(frame, 7, x, y)).any()
    x, y, _, _ = place_in_tile(-30.0, 140.0, 5)  # Australie
    assert not read_png(tile_png(frame, 5, x, y)).any()


# ------------------------------------------------------------------------------------------------ GeoMet : grille, couleurs


def geomet_png(points: list[tuple[float, float]], rgb: tuple[int, int, int], extra: dict | None = None, half: int = 3) -> bytes:
    rgba = np.zeros((NA_ROWS, NA_COLS, 4), dtype=np.uint8)
    for lat, lon in points:
        x, y = NORTH_AMERICA.project(lat, lon)
        col, row = int(x // NORTH_AMERICA.pixel_m), int((NORTH_AMERICA.top_m - y) // NORTH_AMERICA.pixel_m)
        rgba[row - half : row + half + 1, col - half : col + half + 1] = (*rgb, 255)
    for (row, col), colour in (extra or {}).items():
        rgba[row, col] = colour
    return imagecodecs.png_encode(rgba)


def test_north_america_grid_is_the_zoom_6_web_mercator_grid() -> None:
    west, south, east, north = NORTH_AMERICA.bounds
    assert (NA_COLS, NA_ROWS) == (5477, 3394)
    assert west < -170.3 and east > -50.01 and south < 16.93 and north > 67.19
    # Le coin haut-gauche de la boîte GetMap est le coin haut-gauche de la grille (pixel 440 ; 4 017 de la carte au zoom 6).
    corner_lon = 440 / 16384 * 360 - 180
    corner_lat = float(np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * 4017 / 16384)))))
    x, y = NORTH_AMERICA.project(corner_lat, corner_lon)
    assert abs(x) < 1 and abs(y - NORTH_AMERICA.top_m) < 1
    assert abs((NA_BBOX_3857[2] - NA_BBOX_3857[0]) / NA_COLS - NORTH_AMERICA.pixel_m) < 1e-6
    assert abs((NA_BBOX_3857[3] - NA_BBOX_3857[1]) / NA_ROWS - NORTH_AMERICA.pixel_m) < 1e-6


def test_each_colour_of_the_style_gives_the_class_of_its_minimum() -> None:
    for rgb, minimum in GEOMET_COLORS:
        frame = decode_geomet(geomet_png([MONTREAL], rgb), END)
        expected = int(np.searchsorted([0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], minimum, side="right"))
        assert set(np.unique(frame.classes).tolist()) == {0, expected}


def test_geomet_image_puts_the_rain_at_montreal() -> None:
    frame = decode_geomet(geomet_png([MONTREAL], (0, 204, 0)), END)  # 4 à 8 mm/h
    assert frame.end == END and frame.area is NORTH_AMERICA
    for zoom in (4, 6, 8):
        x, y, px, py = place_in_tile(*MONTREAL, zoom)
        assert read_png(tile_png(frame, zoom, x, y))[py, px] == 5


def test_geomet_refuses_another_size_or_another_palette() -> None:
    with pytest.raises(ValueError):
        decode_geomet(imagecodecs.png_encode(np.zeros((100, 100, 4), dtype=np.uint8)), END)
    odd = {(1000 + i, 2000): (12, 34, 56, 255) for i in range(10)}
    with pytest.raises(ValueError, match="palette"):
        decode_geomet(geomet_png([MONTREAL], (0, 204, 0), extra=odd, half=0), END)
    # Quelques pixels inconnus parmi beaucoup de connus : gardés (classe 0), pas de refus.
    frame = decode_geomet(geomet_png([MONTREAL], (0, 204, 0), extra={(1000, 2000): (12, 34, 56, 255)}, half=20), END)
    assert frame.classes[1000, 2000] == 0


# ------------------------------------------------------------------------------------------------ collecteurs

API = "https://api.meteogate.example/eu-eumetnet-weather-radar"
WMS = "https://geomet.example/geomet"
BUCKET = "https://bucket.example/openradar-24h-backup/2026/11/30/OPERA/COMP"


def settings(tmp_path: Path, **extra: str) -> Settings:
    return Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEO_OPERA_API_URL=API, METEO_GEOMET_WMS_URL=WMS, **extra)


def coverage(*names: str) -> dict:
    return {
        "type": "Coverage",
        "links": [
            {"href": "https://creativecommons.org/licenses/by/4.0/", "rel": "license"},
            {"href": "wss://radar.example/ordmqtt", "rel": "items"},
            *({"href": f"{BUCKET}/{name}", "rel": "items"} for name in names),
        ],
    }


def test_opera_latest_picks_the_newest_composite_link() -> None:
    found = opera_latest(coverage("OPERA@20261130T0930@0@DBZH.h5", "OPERA@20261130T0935@0@DBZH.h5", "OPERA@20261130T0935@0@ACRR.h5"))
    assert found is not None and found.epoch == EPOCH and found.url.endswith("T0935@0@DBZH.h5")
    assert opera_latest(coverage()) is None
    with pytest.raises(ValueError):
        opera_latest(["not", "a", "coverage"])


async def test_opera_collector_reads_a_new_composite_once(tmp_path: Path) -> None:
    content = make_opera_h5(opera_data_with([CITIES["Vienne"]], dbz=40.0))
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        if request.url.path.endswith("/locations/0-20010-0-OPERA"):
            params = request.url.params
            assert params["standard_name"] == "DBZH" and params["format"] == "ODIM" and "/" in params["datetime"]
            return httpx.Response(200, json=coverage("OPERA@20261130T0930@0@DBZH.h5", "OPERA@20261130T0935@0@DBZH.h5"))
        if request.url.path.endswith("T0935@0@DBZH.h5"):
            return httpx.Response(200, content=content)
        return httpx.Response(404)

    cfg = settings(tmp_path)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    collector = OperaCollector(client, RadarStore(tmp_path / "europe", keep_seconds=3600, area=EUROPE), cfg)
    seen: list[int] = []
    collector.on_new_frame = lambda frame, stamp: seen.append(frame.epoch)
    now = EPOCH + 260
    assert await collector.refresh(now) is True
    assert collector.store.epochs() == [EPOCH] and seen == [EPOCH] and collector.last_error is None
    assert len(asked) == 2 and asked[0].startswith(API)
    loaded = collector.store.load(EPOCH)
    assert loaded is not None and loaded.classes.max() == 6  # 40 dBZ = 8 à 16 mm/h
    # Pas avant la prochaine image : aucune requête.
    assert await collector.refresh(now + 120) is False and len(asked) == 2
    # Due, mais l'API ne liste rien de plus récent : une seule requête, rien d'écrit.
    assert await collector.refresh(EPOCH + 300 + 250) is False and len(asked) == 3
    await client.aclose()


async def test_opera_collector_survives_an_empty_window_and_a_failing_source(tmp_path: Path) -> None:
    answers = iter([httpx.Response(204), httpx.Response(429, json={"message": "API rate limit exceeded"})])
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: next(answers)))
    collector = OperaCollector(client, RadarStore(tmp_path / "europe", keep_seconds=3600, area=EUROPE), settings(tmp_path))
    assert await collector.refresh(EPOCH) is False and collector.last_error is None
    assert await collector.refresh(EPOCH + 60) is False and "429" in (collector.last_error or "")
    assert collector.store.epochs() == []
    await client.aclose()


async def test_opera_collector_refuses_a_file_whose_name_lies(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/locations/0-20010-0-OPERA"):
            return httpx.Response(200, json=coverage("OPERA@20261130T0940@0@DBZH.h5"))
        return httpx.Response(200, content=make_opera_h5())  # finit à 09 h 35

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    collector = OperaCollector(client, RadarStore(tmp_path / "europe", keep_seconds=3600, area=EUROPE), settings(tmp_path))
    assert await collector.refresh(EPOCH + 600) is False and "09:35" in (collector.last_error or "")
    await client.aclose()


CAPABILITIES = """<WMS_Capabilities><Capability><Layer><Layer queryable="1"><Name>RADAR_1KM_RRAI</Name>
<Dimension name="time" units="ISO8601" default="2026-11-30T09:36:00Z" nearestValue="0">2026-11-30T06:36:00Z/2026-11-30T09:36:00Z/PT6M</Dimension>
</Layer></Layer></Capability></WMS_Capabilities>"""


def test_geomet_latest_reads_the_default_time() -> None:
    assert geomet_latest(CAPABILITIES) == int(datetime(2026, 11, 30, 9, 36, tzinfo=UTC).timestamp())
    with pytest.raises(ValueError):
        geomet_latest("<WMS_Capabilities/>")


async def test_geomet_collector_asks_the_whole_grid_at_the_latest_time(tmp_path: Path) -> None:
    content = geomet_png([MONTREAL], (255, 255, 0))  # 16 à 24 mm/h

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if params.get("request") == "GetCapabilities":
            assert params["layer"] == "RADAR_1KM_RRAI"
            return httpx.Response(200, text=CAPABILITIES)
        if params.get("request") == "GetMap":
            assert params["layers"] == "RADAR_1KM_RRAI" and params["styles"] == "Radar-Rain_Dis-14colors"
            assert params["crs"] == "EPSG:3857" and (params["width"], params["height"]) == (str(NA_COLS), str(NA_ROWS))
            assert params["time"] == "2026-11-30T09:36:00Z"
            bbox = [float(v) for v in params["bbox"].split(",")]
            assert all(abs(a - b) < 0.01 for a, b in zip(bbox, NA_BBOX_3857, strict=True))
            return httpx.Response(200, content=content, headers={"content-type": "image/png"})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    collector = GeoMetCollector(client, RadarStore(tmp_path / "na", keep_seconds=3600, area=NORTH_AMERICA), settings(tmp_path))
    epoch = geomet_latest(CAPABILITIES)
    assert await collector.refresh(epoch + 100) is True
    frame = collector.store.load(epoch)
    assert frame is not None and frame.classes.max() == 7
    await client.aclose()


# ------------------------------------------------------------------------------------------------ routes


def api_client(tmp_path: Path, **extra: str) -> TestClient:
    cfg = Settings(METEO_DB_PATH=str(tmp_path / "api.db"), METEOFRANCE_API_KEY="secret-mf-token-123", **extra)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    return TestClient(create_app(settings=cfg, http_client=client))


def test_routes_serve_europe_and_north_america(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        assert client.get("/v1/radar/europe/frames").status_code == 503
        health = client.get("/v1/health").json()["sources"]
        assert health["opera-radar-europe"]["status"] == "unavailable"
        assert health["eccc-radar-north-america"]["status"] == "unavailable"

        radars = client.app.state.radars
        radars["europe"].store.save(opera_frame_with_rain_at(list(CITIES.values())))
        body = client.get("/v1/radar/europe/frames").json()
        assert body["area"] == "europe" and [f["epoch"] for f in body["frames"]] == [EPOCH]
        assert body["source_model"] == "eumetnet-opera-dbzh" and "EUMETNET" in body["attribution"] and "CC BY 4.0" in body["attribution"]
        assert body["interval_minutes"] == 5 and body["bounds"] == list(EUROPE.bounds)
        assert body["tile_path"] == "/v1/radar/europe/tiles/{epoch}/{z}/{x}/{y}.png"
        for lat, lon in CITIES.values():
            x, y, px, py = place_in_tile(lat, lon, 7)
            r = client.get(f"/v1/radar/europe/tiles/{EPOCH}/7/{x}/{y}.png")
            assert r.status_code == 200 and "immutable" in r.headers["cache-control"]
            assert read_png(r.content)[py, px] == 5

        na_end = datetime(2026, 11, 30, 9, 36, tzinfo=UTC)
        radars["north-america"].store.save(decode_geomet(geomet_png([MONTREAL], (0, 204, 0)), na_end))
        body = client.get("/v1/radar/north-america/frames").json()
        assert body["interval_minutes"] == 6 and "Environment and Climate Change Canada" in body["attribution"]
        x, y, px, py = place_in_tile(*MONTREAL, 6)
        tile = client.get(f"/v1/radar/north-america/tiles/{int(na_end.timestamp())}/6/{x}/{y}.png")
        assert tile.status_code == 200 and read_png(tile.content)[py, px] == 5

        health = client.get("/v1/health").json()["sources"]
        assert health["opera-radar-europe"]["provider"] == "opera-radar-europe"
        # Les zones de Météo-France gardent leurs noms et leur crédit.
        assert "meteofrance-radar" in health and "meteofrance-radar-antilles" in health
        missing = client.get("/v1/radar/asia/frames")
        assert missing.status_code == 404 and "europe" in missing.json()["detail"]


def test_world_areas_can_be_switched_off(tmp_path: Path) -> None:
    with api_client(tmp_path, METEO_RADAR_WORLD_AREAS="") as client:
        assert client.get("/v1/radar/europe/frames").status_code == 404
        assert "opera-radar-europe" not in client.get("/v1/health").json()["sources"]
    assert set(WORLD_AREAS) == {"europe", "north-america"}


def test_a_world_tile_is_a_256_px_png() -> None:
    frame = opera_frame_with_rain_at([CITIES["Rome"]])
    x, y, _, _ = place_in_tile(*CITIES["Rome"], 5)
    assert read_png(tile_png(frame, 5, x, y)).shape == (TILE, TILE)
