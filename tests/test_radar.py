"""Mosaïque radar : projection, classes, tuiles PNG, images gardées, téléchargement et routes.

La projection est comparée aux quatre coins du vrai fichier du 18/11/2026 (`where/UL_lat`, `UL_lon`, …) ; le calage a
aussi été comparé à la carte PIAF le même jour (voir `app/radar_grid.py`).
"""

from __future__ import annotations

import math
import struct
import zlib
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.collectors.radar import FIRST_TRY_AFTER_S, RadarCollector, RadarStore, parse_validity
from app.config import Settings
from app.main import create_app
from app.radar_grid import (
    AREAS,
    METROPOLE,
    PIXEL_M,
    SIZE,
    TILE,
    TOP_M,
    TRANSPARENT_TILE,
    RadarArea,
    RadarFrame,
    decode_hdf5,
    encode_acrr,
    pool_factor,
    project,
    projection_matches,
    tile_png,
)
from app.radar_scale import CODE_TO_CLASS
from tests.radar_h5 import PROJDEF, PROJDEFS, make_h5

END = datetime(2026, 11, 18, 8, 25, tzinfo=UTC)
EPOCH = int(END.timestamp())
PARIS = (48.8566, 2.3522)


def read_png(png: bytes) -> np.ndarray:
    """Les indices de palette d'un PNG indexé de 8 bits (le seul que ce module écrit)."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, size = 8, b"", None
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        kind, body = png[pos + 4 : pos + 8], png[pos + 8 : pos + 8 + length]
        assert zlib.crc32(kind + body) & 0xFFFFFFFF == struct.unpack(">I", png[pos + 8 + length : pos + 12 + length])[0]
        if kind == b"IHDR":
            size = struct.unpack(">II", body[:8])
            assert body[8:10] == bytes([8, 3])
        if kind == b"IDAT":
            idat += body
        pos += 12 + length
    width, height = size
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, width + 1)
    assert not rows[:, 0].any()
    return rows[:, 1:]


def place_in_tile(lat: float, lon: float, z: int) -> tuple[int, int, int, int]:
    n = 2**z
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return int(fx), int(fy), int((fx % 1) * TILE), int((fy % 1) * TILE)


def frame_with_rain_at(lat: float, lon: float, cls: int = 5, half: int = 6) -> RadarFrame:
    classes = np.zeros((SIZE, SIZE), dtype=np.uint8)
    x, y = project(lat, lon)
    col, row = int(x // PIXEL_M), int((TOP_M - y) // PIXEL_M)
    classes[row - half : row + half + 1, col - half : col + half + 1] = cls
    return RadarFrame(end=END, classes=classes)


# ------------------------------------------------------------------------------------------------ projection


def test_projection_reproduces_the_four_corners_of_the_real_file() -> None:
    corners = {  # (lat, lon) lus dans `where` du fichier du 18/11/2026 -> (x, y) attendus : l'image va de 0 à 1 736 000 m
        (53.67, -9.965): (0.0, TOP_M),
        (52.54813781717718, 17.564202528305234): (SIZE * PIXEL_M, TOP_M),
        (38.14493289858148, -6.715173408021557): (0.0, 0.0),
        (37.45745953865351, 11.976054526221487): (SIZE * PIXEL_M, 0.0),
    }
    for (lat, lon), (x, y) in corners.items():
        px, py = project(lat, lon)
        assert float(px) == pytest.approx(x, abs=0.05)
        assert float(py) == pytest.approx(y, abs=0.05)


def test_north_is_up_and_east_is_right() -> None:
    x0, y0 = project(46.0, 2.0)
    assert project(47.0, 2.0)[1] > y0  # plus au nord : plus haut
    assert project(46.0, 3.0)[0] > x0  # plus à l'est : plus à droite


# ------------------------------------------------------------------------------------------------ classes et fichier


def test_classify_thresholds_nodata_and_dry() -> None:
    # une unité = 0,01 mm en 5 min = 0,12 mm/h
    raw = np.array([[0, 1, 4, 5, 9, 17, 34, 5334, 65534, 65535]], dtype=np.uint16)
    assert CODE_TO_CLASS[encode_acrr(raw)].tolist() == [[0, 1, 1, 2, 3, 4, 5, 9, 0, 0]]


# `where/projdef` des quatre mosaïques lus dans les fichiers du 14/12/2026 : Météo-France y a écrit les fausses origines en simple
# précision, à quelques décimètres de celles des fichiers du 18/11 et du 21/11. Ils ont été refusés pendant presque quatre jours.
PROJDEFS_2026_12_14 = {
    "france": b"+proj=stere +lat_0=90 +lon_0=0 +lat_ts=45 +ellps=WGS84 +x_0=619652.06 +y_0=5262818.50 +datum=WGS84 +units=m",
    "antilles": b"+proj=merc +lat_0=0 +lon_0=0 +lat_ts=15.501 +ellps=WGS84 +datum=WGS84 +units=m +x_0=7081535.00 +y_0=-1135674.50",
    "reunion": b"+proj=merc +lat_0=0 +lon_0=0 +lat_ts=-20.387 +ellps=WGS84 +datum=WGS84 +units=m +x_0=-5323837.50 +y_0=2681326.25",
    "new-caledonia": b"+proj=merc +lat_0=0 +lon_0=0 +lat_ts=-17 +ellps=WGS84 +datum=WGS84 +units=m +x_0=-17005788.00 +y_0=3001128.50",
}


@pytest.mark.parametrize("slug", list(PROJDEFS_2026_12_14))
def test_decode_reads_the_files_of_14_12_with_single_precision_false_origins(slug: str) -> None:
    area = AREAS[slug] if slug != "france" else METROPOLE
    data = np.zeros((area.rows, area.cols), dtype=np.uint16)
    data[10, 20] = 1000
    frame = decode_hdf5(make_h5(data, projdef=PROJDEFS_2026_12_14[slug], area=area), area)
    assert frame.classes[10, 20] == 9


def test_projection_tolerance_is_for_the_false_origins_only() -> None:
    expected = METROPOLE.expected_proj
    assert projection_matches(PROJDEF.decode(), expected)
    assert projection_matches(PROJDEFS_2026_12_14["france"].decode(), expected)
    # An origin 50 m off, an angle off, another name or a missing parameter are still refused.
    assert not projection_matches(PROJDEF.decode().replace("x_0=619652.07", "x_0=619702.07"), expected)
    assert not projection_matches(PROJDEF.decode().replace("lat_ts=45", "lat_ts=45.5"), expected)
    assert not projection_matches(PROJDEF.decode().replace("+proj=stere", "+proj=merc"), expected)
    assert not projection_matches(PROJDEF.decode().replace("+ellps=WGS84", ""), expected)


def test_decode_reads_time_classes_and_refuses_what_it_does_not_know() -> None:
    data = np.zeros((SIZE, SIZE), dtype=np.uint16)
    data[100, 200] = 1000  # 120 mm/h
    data[0, 0] = 65535
    frame = decode_hdf5(make_h5(data))
    assert frame.end == END and frame.epoch == EPOCH
    assert frame.classes[100, 200] == 9 and frame.classes[0, 0] == 0 and frame.classes.shape == (SIZE, SIZE)
    with pytest.raises(ValueError, match="projection"):
        decode_hdf5(make_h5(projdef=PROJDEF.replace(b"lat_ts=45", b"lat_ts=60")))
    with pytest.raises(ValueError, match="grandeur"):
        decode_hdf5(make_h5(quantity=b"DBZH"))
    with pytest.raises(ValueError, match="HDF5"):
        decode_hdf5(b"pas un fichier")


def test_pooling_keeps_the_strongest_class_of_each_block() -> None:
    classes = np.zeros((SIZE, SIZE), dtype=np.uint8)
    classes[3, 5] = 7
    frame = RadarFrame(end=END, classes=classes)
    assert CODE_TO_CLASS[frame.pooled(4)[0, 1]] == 7 and frame.pooled(4).shape == (SIZE // 4, SIZE // 4)
    assert frame.pooled(1) is frame.codes and np.array_equal(frame.classes, classes)
    with pytest.raises(ValueError):
        frame.pooled(3)


def test_pool_factor_follows_the_zoom() -> None:
    assert pool_factor(3) == 8 and pool_factor(10) == 1
    factors = [pool_factor(z) for z in range(3, 11)]
    assert factors == sorted(factors, reverse=True)  # plus on zoome, moins on réduit


# ------------------------------------------------------------------------------------------------ tuiles


@pytest.mark.parametrize("zoom", [6, 8, 9])
def test_tile_puts_the_rain_where_it_is(zoom: int) -> None:
    frame = frame_with_rain_at(*PARIS, cls=5, half=12)
    x, y, px, py = place_in_tile(*PARIS, zoom)
    image = read_png(tile_png(frame, zoom, x, y))
    assert image.shape == (TILE, TILE)
    assert image[py, px] == 5


def test_tile_rain_does_not_leak_to_a_distant_pixel() -> None:
    frame = frame_with_rain_at(*PARIS, cls=5, half=6)  # 6,5 km de côté
    x, y, _, _ = place_in_tile(*PARIS, 9)
    image = read_png(tile_png(frame, 9, x, y))
    assert 0 < (image == 5).sum() < TILE * TILE // 4
    assert image[0, 0] == 0 or image[TILE - 1, TILE - 1] == 0


def test_tile_is_transparent_outside_the_grid_or_without_rain() -> None:
    frame = frame_with_rain_at(*PARIS)
    assert tile_png(frame, 8, 0, 0) == TRANSPARENT_TILE  # Pacifique, loin de la grille
    dry = RadarFrame(end=END, classes=np.zeros((SIZE, SIZE), dtype=np.uint8))
    assert tile_png(dry, 8, *place_in_tile(*PARIS, 8)[:2]) == TRANSPARENT_TILE
    with pytest.raises(ValueError):
        tile_png(frame, 8, 256, 0)
    with pytest.raises(ValueError):
        tile_png(frame, 11, 0, 0)


def test_png_is_small_and_valid() -> None:
    frame = frame_with_rain_at(*PARIS, half=40)
    png = tile_png(frame, 8, *place_in_tile(*PARIS, 8)[:2])
    assert png != TRANSPARENT_TILE and len(png) < 20_000


def _png_chunks(png: bytes) -> dict[bytes, bytes]:
    chunks: dict[bytes, bytes] = {}
    pos = 8
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        kind, body = png[pos + 4 : pos + 8], png[pos + 8 : pos + 8 + length]
        chunks[kind] = body
        pos += 12 + length
    return chunks


@pytest.mark.parametrize("zoom", [7, 8, 10])
def test_radar_tile_bilinear_smooths_sharp_step_at_fine_zooms(zoom: int) -> None:
    from app.radar_grid import PALETTE

    classes = np.zeros((SIZE, SIZE), dtype=np.uint8)
    x, y = project(*PARIS)
    col, row = int(x // PIXEL_M), int((TOP_M - y) // PIXEL_M)
    classes[row - 16 : row + 17, col : col + 20] = 7
    frame = RadarFrame(end=END, classes=classes)
    tx, ty, _, _ = place_in_tile(*PARIS, zoom)
    png = tile_png(frame, zoom, tx, ty)
    unique = set(np.unique(read_png(png)).tolist())
    # Le bord se fond par des classes intermédiaires (à la maille la plus proche, il n'y aurait que 0 et 7), sans dépasser la pluie.
    assert 7 in unique and unique & {1, 2, 3, 4, 5, 6}, f"z={zoom} : {unique}"
    assert max(unique) == 7
    # La tuile interpolée reste un PNG 8 bits à palette, avec la même palette et la même transparence.
    chunks = _png_chunks(png)
    assert chunks[b"IHDR"][8:10] == bytes((8, 3))
    assert chunks[b"PLTE"] == b"".join(bytes(c[:3]) for c in PALETTE)
    assert chunks[b"tRNS"] == bytes(c[3] for c in PALETTE)


def test_radar_tile_interpolates_only_where_the_image_is_not_reduced() -> None:
    # La même marche (sec | classe 7) à tous les zooms : des classes intermédiaires n'apparaissent qu'aux zooms où l'image n'est
    # pas réduite (`pool_factor` = 1 : z >= 7 pour la métropole) ; ailleurs, chaque bloc garde sa classe maximale (0 ou 7).
    classes = np.zeros((SIZE, SIZE), dtype=np.uint8)
    x, y = project(*PARIS)
    col, row = int(x // PIXEL_M), int((TOP_M - y) // PIXEL_M)
    classes[row - 16 : row + 17, col : col + 20] = 7
    frame = RadarFrame(end=END, classes=classes)
    smoothed = set()
    for zoom in range(3, 11):
        tx, ty, _, _ = place_in_tile(*PARIS, zoom)
        unique = set(np.unique(read_png(tile_png(frame, zoom, tx, ty))).tolist())
        assert 7 in unique, f"z={zoom} : {unique}"
        if unique & {1, 2, 3, 4, 5, 6}:
            smoothed.add(zoom)
    assert smoothed == {z for z in range(3, 11) if pool_factor(z) == 1} == set(range(7, 11))


@pytest.mark.parametrize("zoom", [8, 10])
def test_radar_tile_handles_grid_corners_cleanly(zoom: int) -> None:
    classes = np.zeros((SIZE, SIZE), dtype=np.uint8)
    classes[0:6, 0:6] = 5
    classes[-6:, -6:] = 5
    frame = RadarFrame(end=END, classes=classes)
    for lat, lon in ((53.67, -9.965), (37.45745953865351, 11.976054526221487)):
        tx, ty, _, _ = place_in_tile(lat, lon, zoom)
        image = read_png(tile_png(frame, zoom, tx, ty))
        assert image.shape == (TILE, TILE)
        # La tache du coin garde sa classe 5 et son bord intérieur se fond ; rien n'est dessiné hors de la grille.
        unique = set(np.unique(image).tolist())
        assert 5 in unique and max(unique) == 5 and unique & {1, 2, 3, 4}, f"z={zoom}, coin ({lat}, {lon}) : {unique}"


# ------------------------------------------------------------------------------------------------ images gardées


def test_store_saves_loads_lists_and_purges(tmp_path: Path) -> None:
    store = RadarStore(tmp_path / "radar", keep_seconds=3600, memory_frames=1)
    assert store.epochs() == [] and store.load(EPOCH) is None
    old = RadarFrame(end=datetime.fromtimestamp(EPOCH - 7200, tz=UTC), classes=np.zeros((SIZE, SIZE), dtype=np.uint8))
    new = frame_with_rain_at(*PARIS)
    store.save(old)
    store.save(new)
    assert store.epochs() == [EPOCH - 7200, EPOCH]
    loaded = store.load(EPOCH)
    assert loaded is not None and np.array_equal(loaded.classes, new.classes)
    assert store.load(EPOCH - 7200) is not None
    assert list(store._memory) == [EPOCH - 7200]  # une seule image en mémoire
    assert store.purge(now=EPOCH + 60) == 1
    assert store.epochs() == [EPOCH]
    (tmp_path / "radar" / "123.rz").write_bytes(b"corrompu")
    assert store.load(123) is None


# ------------------------------------------------------------------------------------------------ téléchargement


def doc(valid: str) -> dict:
    return {"links": [{"rel": "self"}, {"validity_time": valid, "href": "x"}]}


def test_parse_validity() -> None:
    assert parse_validity(doc("2026-11-18T08:25:00Z")) == EPOCH
    for bad in ({}, {"links": []}, [], {"links": [{"rel": "x"}]}):
        with pytest.raises(ValueError):
            parse_validity(bad)


def make_collector(tmp_path: Path, handler, key: str | None = "secret-mf-token-123", enabled: bool = True):
    settings = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY=key, METEO_RADAR_ENABLED=enabled)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return RadarCollector(client, RadarStore(tmp_path / "radar", 3600), settings)


async def test_refresh_downloads_a_new_image_once_and_only_when_due(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        assert request.headers["apikey"] == "secret-mf-token-123"
        if request.url.path.endswith("/produit"):
            assert request.url.params["maille"] == "500"
            return httpx.Response(200, content=make_h5())
        return httpx.Response(200, json=doc("2026-11-18T08:25:00Z"))

    collector = make_collector(tmp_path, handler)
    assert await collector.refresh(now=EPOCH + 150) is True
    assert collector.store.epochs() == [EPOCH] and collector.last_success_at == EPOCH + 150
    assert len(calls) == 2
    # le pas suivant n'est pas encore publié : ni le document ni le fichier ne sont redemandés avant l'heure
    assert await collector.refresh(now=EPOCH + 200) is False
    assert len(calls) == 2
    # l'heure est venue, mais la source n'a pas de nouvelle image : le document seulement, puis on attend 45 s
    assert await collector.refresh(now=EPOCH + FIRST_TRY_AFTER_S + 1) is False
    assert len(calls) == 3 and calls[-1].endswith("LAME_D_EAU")
    assert await collector.refresh(now=EPOCH + FIRST_TRY_AFTER_S + 20) is False
    assert len(calls) == 3


async def test_refresh_survives_a_failing_source_and_hides_the_key(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("échec avec secret-mf-token-123")

    collector = make_collector(tmp_path, handler)
    assert await collector.refresh(now=EPOCH) is False
    assert collector.last_error and "secret-mf-token-123" not in collector.last_error
    assert collector.store.epochs() == []


async def test_refresh_does_nothing_without_a_key_or_when_switched_off(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("aucun appel attendu")

    assert await make_collector(tmp_path, handler, key=None).refresh(now=EPOCH) is False
    assert await make_collector(tmp_path, handler, enabled=False).refresh(now=EPOCH) is False


# ------------------------------------------------------------------------------------------------ routes


def api_client(tmp_path: Path) -> TestClient:
    settings = Settings(METEO_DB_PATH=str(tmp_path / "api.db"), METEOFRANCE_API_KEY="secret-mf-token-123")
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    return TestClient(create_app(settings=settings, http_client=client))


def test_routes_without_an_image(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        check_without_image(client)


def check_without_image(client: TestClient) -> None:
    assert client.get("/v1/radar/frames").status_code == 503
    assert client.get(f"/v1/radar/tiles/{EPOCH}/8/128/90.png").status_code == 404
    radar = client.get("/v1/health").json()["sources"]["meteofrance-radar"]
    assert radar["status"] == "unavailable" and radar["updated_at"] is None


def test_routes_serve_frames_and_tiles(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        check_with_image(client)


def check_with_image(client: TestClient) -> None:
    client.app.state.radar.store.save(frame_with_rain_at(*PARIS, half=12))
    body = client.get("/v1/radar/frames").json()
    assert [f["epoch"] for f in body["frames"]] == [EPOCH]
    assert body["frames"][0]["time"].startswith("2026-11-18T08:25:00")
    assert body["source_model"] == "meteofrance-lame-d-eau" and "Météo-France" in body["attribution"]
    assert body["bounds"][0] < -9 and body["bounds"][3] > 53 and (body["min_zoom"], body["max_zoom"]) == (3, 10)
    assert [c["min_mm_h"] for c in body["legend"]] == [0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    assert body["legend"][0]["color"] == "#a6cee3" and body["legend"][-1]["alpha"] == 1.0
    x, y, px, py = place_in_tile(*PARIS, 8)
    r = client.get(f"/v1/radar/tiles/{EPOCH}/8/{x}/{y}.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert "immutable" in r.headers["cache-control"]
    assert read_png(r.content)[py, px] == 5
    assert client.get(f"/v1/radar/tiles/{EPOCH + 300}/8/{x}/{y}.png").status_code == 404
    assert client.get(f"/v1/radar/tiles/{EPOCH}/8/256/0.png").status_code == 404
    assert client.get(f"/v1/radar/tiles/{EPOCH}/11/0/0.png").status_code == 404
    health = client.get("/v1/health").json()["sources"]["meteofrance-radar"]
    assert health["provider"] == "meteofrance-radar"


# ------------------------------------------------------------------------------------------------ zones d'outre-mer
# Fichiers `LAME_D_EAU` des mosaïques ANTILLES, REUNION et NOUVELLE-CALEDONIE lus le 21/11/2026 (Mercator, grilles rectangulaires).

OVERSEAS = [
    # slug, coins (lat, lon) lus dans `where` du vrai fichier : UL, UR, LL, LR ; un point dans la zone vue par les radars
    (
        "antilles",
        {
            "UL": (21.0, -66.0),
            "UR": (20.99999999999914, -57.006187389821896),
            "LL": (10.594135757192138, -65.99999999999999),
            "LR": (10.594135757192138, -57.006187389821896),
        },
        (14.65, -61.0),  # Martinique
    ),
    (
        "reunion",
        {
            "UL": (-16.0, 51.0),
            "UR": (-15.99999999999907, 62.01648998117064),
            "LL": (-25.013510674875672, 50.99999999999999),
            "LR": (-25.013510674875672, 62.01648998117064),
        },
        (-21.1, 55.5),  # La Réunion
    ),
    (
        "new-caledonia",
        {
            "UL": (-16.2, 159.7),
            "UR": (-16.19999999999907, 171.57012385556823),
            "LL": (-27.267467681253866, 159.7),
            "LR": (-27.267467681253866, 171.57012385556823),
        },
        (-22.27, 166.45),  # Nouméa
    ),
]


@pytest.mark.parametrize(("slug", "corners", "place"), OVERSEAS)
def test_overseas_projection_reproduces_the_four_corners_of_the_real_file(slug: str, corners: dict, place: tuple) -> None:
    area = AREAS[slug]
    expected = {"UL": (0.0, area.top_m), "UR": (area.cols * PIXEL_M, area.top_m), "LL": (0.0, 0.0), "LR": (area.cols * PIXEL_M, 0.0)}
    for corner, (lat, lon) in corners.items():
        px, py = area.project(lat, lon)
        assert float(px) == pytest.approx(expected[corner][0], abs=0.05)
        assert float(py) == pytest.approx(expected[corner][1], abs=0.05)
    west, south, east, north = area.bounds  # the box served is the box of the file, widened by at most 0.02 degree
    assert west == pytest.approx(corners["UL"][1], abs=0.02) and east == pytest.approx(corners["UR"][1], abs=0.02)
    assert north == pytest.approx(corners["UL"][0], abs=0.02) and south == pytest.approx(corners["LL"][0], abs=0.02)


@pytest.mark.parametrize(("slug", "corners", "place"), OVERSEAS)
def test_overseas_decode_refuses_another_zones_file_and_reads_its_own(slug: str, corners: dict, place: tuple) -> None:
    area = AREAS[slug]
    data = np.zeros((area.rows, area.cols), dtype=np.uint16)
    data[10, 20] = 1000
    frame = decode_hdf5(make_h5(data, projdef=PROJDEFS[slug], area=area), area)
    assert frame.area is area and frame.classes.shape == (area.rows, area.cols) and frame.classes[10, 20] == 9
    other = AREAS["reunion" if slug != "reunion" else "antilles"]
    with pytest.raises(ValueError, match="projection"):
        decode_hdf5(make_h5(projdef=PROJDEFS[slug], area=area), other)
    with pytest.raises(ValueError, match="projection"):
        decode_hdf5(make_h5(area=area), area)  # the metropolitan projdef is not the one of the area


@pytest.mark.parametrize(("slug", "corners", "place"), OVERSEAS)
@pytest.mark.parametrize("zoom", [5, 7, 9])
def test_overseas_tile_puts_the_rain_where_it_is(slug: str, corners: dict, place: tuple, zoom: int) -> None:
    area = AREAS[slug]
    classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    x, y = area.project(*place)
    col, row = int(x // PIXEL_M), int((area.top_m - y) // PIXEL_M)
    classes[row - 6 : row + 7, col - 6 : col + 7] = 5
    frame = RadarFrame(end=END, classes=classes, area=area)
    tx, ty, px, py = place_in_tile(*place, zoom)
    image = read_png(tile_png(frame, zoom, tx, ty))
    assert image[py, px] == 5
    assert image.max() == 5 and (image == 5).sum() < TILE * TILE // 2  # a patch of 7 km, not the whole tile
    # a tile on the other side of the Earth does not touch the grid
    assert tile_png(frame, 7, (tx * 2 ** (7 - zoom) + 64) % 128, 60) == TRANSPARENT_TILE


def test_a_grid_that_is_not_a_multiple_of_the_pooling_factor_keeps_its_edge() -> None:
    area = AREAS["antilles"]  # 2310 x 1930: neither is a multiple of 8
    classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    classes[-1, -1] = 7
    classes[0, 0] = 3
    frame = RadarFrame(end=END, classes=classes, area=area)
    for factor in (2, 4, 8):
        pooled = CODE_TO_CLASS[frame.pooled(factor)]
        assert pooled.shape == (-(-area.rows // factor), -(-area.cols // factor))
        assert pooled[-1, -1] == 7 and pooled[0, 0] == 3


def test_store_of_an_overseas_area_keeps_its_shape(tmp_path: Path) -> None:
    area = AREAS["reunion"]
    store = RadarStore(tmp_path / "reunion", keep_seconds=3600, area=area)
    classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    classes[5, 6] = 4
    store.save(RadarFrame(end=END, classes=classes, area=area))
    loaded = store.load(EPOCH)
    assert loaded is not None and loaded.area is area and loaded.classes[5, 6] == 4
    # an image of another grid (the metropolitan one) is not an image of this area
    other = RadarStore(tmp_path / "reunion", keep_seconds=3600)
    assert other.load(EPOCH) is None


async def test_the_collector_of_an_overseas_area_asks_its_own_zone(tmp_path: Path) -> None:
    area = AREAS["antilles"]
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path.endswith("/produit"):
            return httpx.Response(200, content=make_h5(projdef=PROJDEFS["antilles"], area=area))
        return httpx.Response(200, json=doc("2026-11-18T08:25:00Z"))

    settings = Settings(METEO_DB_PATH=str(tmp_path / "c.db"), METEOFRANCE_API_KEY="secret-mf-token-123")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    collector = RadarCollector(client, RadarStore(tmp_path / "antilles", 3600, area=area), settings, area)
    assert await collector.refresh(now=EPOCH + 150) is True
    assert calls == [
        "/public/DPRadar/v1/mosaiques/ANTILLES/observations/LAME_D_EAU",
        "/public/DPRadar/v1/mosaiques/ANTILLES/observations/LAME_D_EAU/produit",
    ]
    assert collector.store.epochs() == [EPOCH]


def test_routes_serve_the_overseas_areas_and_keep_the_old_ones(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        assert client.get("/v1/radar/atlantis/frames").status_code == 404
        assert client.get("/v1/radar/antilles/frames").status_code == 503  # nothing downloaded yet
        area = AREAS["antilles"]
        classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
        x, y = area.project(14.65, -61.0)
        col, row = int(x // PIXEL_M), int((area.top_m - y) // PIXEL_M)
        classes[row - 8 : row + 9, col - 8 : col + 9] = 6
        client.app.state.radars["antilles"].store.save(RadarFrame(end=END, classes=classes, area=area))
        body = client.get("/v1/radar/antilles/frames").json()
        assert body["area"] == "antilles" and [f["epoch"] for f in body["frames"]] == [EPOCH]
        assert body["tile_path"] == "/v1/radar/antilles/tiles/{epoch}/{z}/{x}/{y}.png"
        assert body["bounds"][0] == -66.0 and body["bounds"][3] == 21.0
        tx, ty, px, py = place_in_tile(14.65, -61.0, 8)
        tile = client.get(f"/v1/radar/antilles/tiles/{EPOCH}/8/{tx}/{ty}.png")
        assert tile.status_code == 200 and read_png(tile.content)[py, px] == 6
        # the metropolitan routes are untouched, and do not serve the Antilles' image
        assert client.get("/v1/radar/frames").status_code == 503
        assert client.get(f"/v1/radar/tiles/{EPOCH}/8/{tx}/{ty}.png").status_code == 404
        assert client.get("/v1/radar/france/frames").status_code == 503
        sources = client.get("/v1/health").json()["sources"]
        assert sources["meteofrance-radar-antilles"]["status"] in ("fresh", "stale")
        for name in ("meteofrance-radar", "meteofrance-radar-reunion", "meteofrance-radar-new-caledonia"):
            assert sources[name]["status"] == "unavailable"


def test_isolated_class_9_cell_preserves_peak_with_conical_profile_and_8_neighbor_ridges() -> None:
    from app.radar_grid import (
        _CLASS_TO_LOG,
        _LOG_THRESHOLDS,
        _isolated_peak_mask,
        _sample_bilinear,
        tile_lonlat,
    )
    from app.radar_world import EUROPE

    r_core, r_cone = 0.18, 0.65
    classes = np.zeros((SIZE, SIZE), dtype=np.uint8)
    x, y = project(*PARIS)
    col, row = int(x // PIXEL_M), int((TOP_M - y) // PIXEL_M)
    classes[row, col] = 9
    frame = RadarFrame(end=END, classes=classes)
    tx, ty, _, _ = place_in_tile(*PARIS, 10)
    image = read_png(tile_png(frame, 10, tx, ty))

    # 1. Exact pixel-for-pixel match with the conical convex blend at z=10, preserving intermediate rings 6, 7, 8.
    lon_grid, lat_grid = tile_lonlat(10, tx, ty)
    px, py = project(lat_grid, lon_grid)
    base_img, _ = _sample_bilinear(classes, METROPOLE, px, py, preserve_peaks=False)
    dx = np.abs(px / PIXEL_M - (col + 0.5))
    dy = np.abs((TOP_M - py) / PIXEL_M - (row + 0.5))
    dist = np.hypot(dx, dy)
    bilin_log = np.where((dx < 1.0) & (dy < 1.0), (1.0 - dx) * (1.0 - dy) * float(_CLASS_TO_LOG[9]), 0.0)
    w = np.clip((r_cone - dist) / (r_cone - r_core), 0.0, 1.0)
    cone_log = np.where(
        bilin_log >= float(_LOG_THRESHOLDS[0]),
        bilin_log + w * (float(_CLASS_TO_LOG[9]) - bilin_log),
        bilin_log,
    )
    expected = np.searchsorted(_LOG_THRESHOLDS, cone_log.astype(np.float32), side="right").astype(np.uint8)
    assert int((expected == 9).sum()) >= 3
    for ring_cls in (6, 7, 8, 9):
        assert int((image == ring_cls).sum()) > 0, f"missing intermediate class-{ring_cls} ring around class-9 core"
    adjacent_to_9 = np.unique(np.concatenate([np.roll(image, k, axis=h)[image == 9] for k in (-1, 1) for h in (0, 1)]))
    assert int(adjacent_to_9.min()) >= 7
    assert np.array_equal(image, expected)
    assert np.array_equal(image > 0, base_img > 0)

    # 2. Pixel-step-relative core at z=7 and z=8: >= 99/100 isolated class-9 cells hit class 9 without blinking.
    for z in (7, 8):
        zx, zy, _, _ = place_in_tile(*PARIS, z)
        hits = 0
        for dr in range(10):
            for dc in range(10):
                grid_100 = np.zeros((SIZE, SIZE), dtype=np.uint8)
                grid_100[row + dr, col + dc] = 9
                fr_100 = RadarFrame(end=END, classes=grid_100)
                peak_seen = max(
                    int(read_png(tile_png(fr_100, z, zx + ox, zy + oy)).max())
                    for ox in (-1, 0, 1)
                    for oy in (-1, 0, 1)
                )
                hits += int(peak_seen == 9)
        assert hits >= 99, f"radar z={z} hit rate {hits}/100 < 99/100"

    # 3. Weak isolated class-1 cell never widens wet surface at z=7..10.
    weak = np.zeros((SIZE, SIZE), dtype=np.uint8)
    weak[row, col] = 1
    weak_frame = RadarFrame(end=END, classes=weak)
    for z in range(7, 11):
        zx, zy, _, _ = place_in_tile(*PARIS, z)
        zlon, zlat = tile_lonlat(z, zx, zy)
        zpx, zpy = project(zlat, zlon)
        weak_base, _ = _sample_bilinear(weak, METROPOLE, zpx, zpy, preserve_peaks=False)
        weak_got = read_png(tile_png(weak_frame, z, zx, zy))
        assert np.array_equal(weak_got, weak_base)

    # 4. OPERA at z <= 6 (where pool_factor is already 1 at z=6) stays pixel-for-pixel untouched.
    oz, ox, oy = 6, 34, 21
    olon, olat = tile_lonlat(oz, ox, oy)
    opx, opy = EUROPE.project(olat, olon)
    oi, oj = opx / EUROPE.pixel_m, (EUROPE.top_m - opy) / EUROPE.pixel_m
    orow, ocol = np.argwhere((np.hypot(oi % 1 - 0.5, oj % 1 - 0.5) < 0.34) & (np.hypot(oi % 1 - 0.5, oj % 1 - 0.5) > 0.30))[0]
    oclasses = np.zeros((EUROPE.rows, EUROPE.cols), dtype=np.uint8)
    oclasses[int(oj[orow, ocol]), int(oi[orow, ocol])] = 9
    oframe = RadarFrame(end=END, classes=oclasses, area=EUROPE)
    obase, _ = _sample_bilinear(oclasses, EUROPE, opx, opy, preserve_peaks=False)
    assert int(obase[orow, ocol]) < 9
    assert np.array_equal(read_png(tile_png(oframe, oz, ox, oy)), obase)

    # 5. 1x2 isolated doublet promotes both cores, while cardinal AND diagonal (45°/135°) 1x3 and 1x10 ridges stay unpromoted.
    for length, should_promote in ((2, True), (3, False), (10, False)):
        ridge = np.zeros((24, 24), dtype=np.uint8)
        ridge[10, 5 : 5 + length] = 9
        rpx = (np.arange(length, dtype=np.float64) + 5.5) * PIXEL_M
        rpy = np.full(length, TOP_M - 10.6 * PIXEL_M)
        rbase, _ = _sample_bilinear(ridge, METROPOLE, rpx, rpy, preserve_peaks=False)
        rgot, _ = _sample_bilinear(ridge, METROPOLE, rpx, rpy, preserve_peaks=True)
        if should_promote:
            assert rgot.tolist() == [9, 9]
        else:
            assert np.array_equal(rgot, rbase)

    for diag_len in (3, 10):
        for sign in (1, -1):
            diag = np.zeros((SIZE, SIZE), dtype=np.uint8)
            for k in range(diag_len):
                diag[row - 5 + k, col - 5 + sign * k] = 9
            assert _isolated_peak_mask(diag, row - 8, row + 8, col - 18, col + 18) is None
            diag_base, _ = _sample_bilinear(diag, METROPOLE, px, py, preserve_peaks=False)
            assert np.array_equal(read_png(tile_png(RadarFrame(end=END, classes=diag), 10, tx, ty)), diag_base)

    # 6. Straight step edge (0 | 7) and 5x5 plateau stay pixel-for-pixel identical to pure bilinear interpolation.
    edge = np.zeros((SIZE, SIZE), dtype=np.uint8)
    edge[:, col:] = 7
    edge_base, _ = _sample_bilinear(edge, METROPOLE, px, py, preserve_peaks=False)
    assert np.array_equal(read_png(tile_png(RadarFrame(end=END, classes=edge), 10, tx, ty)), edge_base)

    plateau = np.zeros((SIZE, SIZE), dtype=np.uint8)
    plateau[row - 2 : row + 3, col - 2 : col + 3] = 9
    plat_base, _ = _sample_bilinear(plateau, METROPOLE, px, py, preserve_peaks=False)
    assert np.array_equal(read_png(tile_png(RadarFrame(end=END, classes=plateau), 10, tx, ty)), plat_base)


def _pixel_centres_in_cells(area: RadarArea, zoom: int, tx: int, ty: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The centres of the 256 x 256 pixels of a tile: in metres of the grid (`px`, `py`) and in cells of the grid (`fx`, `fy`)."""
    from app.radar_grid import tile_lonlat

    lon_grid, lat_grid = tile_lonlat(zoom, tx, ty)
    px, py = area.project(lat_grid, lon_grid)
    return px, py, px / area.pixel_m, (area.top_m - py) / area.pixel_m


def _isolated_cells_at(fx: np.ndarray, fy: np.ndarray, wanted: np.ndarray, apart: int = 12) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Among the points `wanted` (a mask over `fx`, `fy`), those that sit within 0.02 cell of the centre of a cell, kept far
    enough from one another for their cells to stay isolated: the cells (row, column) and the points (index in the mask)."""
    on_a_centre = wanted & (np.abs(fx % 1.0 - 0.5) < 0.02) & (np.abs(fy % 1.0 - 0.5) < 0.02)
    cells: list[tuple[int, int]] = []
    points: list[tuple[int, int]] = []
    for i, j in np.argwhere(on_a_centre):
        row, col = int(fy[i, j]), int(fx[i, j])
        if all(max(abs(row - r), abs(col - c)) >= apart for r, c in cells):
            cells.append((row, col))
            points.append((int(i), int(j)))
    return cells, points


@pytest.mark.parametrize(
    ("area_name", "place"),
    [("france", (48.58, 7.75)), ("europe", (48.39, -4.49))],
    ids=["french-mosaic-at-strasbourg", "european-mosaic-at-brest"],
)
@pytest.mark.parametrize("zoom", [7, 8, 9])
def test_an_isolated_peak_keeps_its_core_where_the_grid_is_turned_away_from_north(
    area_name: str, place: tuple[float, float], zoom: int
) -> None:
    """The radar grid is turned away from north as soon as one leaves its central meridian: by about 8 degrees at Strasbourg
    on the French mosaic, 12 degrees at Brest on the European one. A core box tested along the axes of the grid then leaves
    holes between the screen pixels, at the corner shared by four of them. An isolated cell must give one pixel of its own
    class wherever its centre falls: otherwise it loses its core from one frame to the next as it moves."""
    from app.radar_world import EUROPE

    area = METROPOLE if area_name == "france" else EUROPE
    tx, ty, _, _ = place_in_tile(*place, zoom)
    _, _, fx, fy = _pixel_centres_in_cells(area, zoom, tx, ty)

    # 1. The worst place: a cell whose centre sits where four pixels meet.
    cx = (fx[:-1, :-1] + fx[:-1, 1:] + fx[1:, :-1] + fx[1:, 1:]) / 4.0
    cy = (fy[:-1, :-1] + fy[:-1, 1:] + fy[1:, :-1] + fy[1:, 1:]) / 4.0
    inner = np.zeros(cx.shape, dtype=bool)
    inner[8:-8, 8:-8] = True
    cells, corners = _isolated_cells_at(cx, cy, inner)
    assert len(cells) >= 5, f"only {len(cells)} cells sit on a pixel corner: the tile no longer tests anything"
    classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    for row, col in cells:
        classes[row, col] = 9
    image = read_png(tile_png(RadarFrame(end=END, classes=classes, area=area), zoom, tx, ty))
    assert [int(image[i : i + 2, j : j + 2].max()) for i, j in corners] == [9] * len(cells)

    # 2. Anywhere: every cell of a lattice of isolated cells keeps its class next to the pixel nearest to its centre.
    step = {7: 24, 8: 12, 9: 6}[zoom]
    row_lo, row_hi = max(3, int(fy.min()) + 2), min(area.rows - 3, int(fy.max()) - 2)
    col_lo, col_hi = max(3, int(fx.min()) + 2), min(area.cols - 3, int(fx.max()) - 2)
    lattice = np.zeros((area.rows, area.cols), dtype=np.uint8)
    lattice[row_lo:row_hi:step, col_lo:col_hi:step] = 9
    image = read_png(tile_png(RadarFrame(end=END, classes=lattice, area=area), zoom, tx, ty))
    seen = lost = 0
    for row in range(row_lo, row_hi, step):
        for col in range(col_lo, col_hi, step):
            i, j = np.unravel_index(np.argmin((fx - (col + 0.5)) ** 2 + (fy - (row + 0.5)) ** 2), fx.shape)
            if 3 <= i <= TILE - 4 and 3 <= j <= TILE - 4:
                seen += 1
                lost += int(image[i - 1 : i + 2, j - 1 : j + 2].max()) != 9
    assert seen >= 40, f"only {seen} cells of the lattice fall in the tile"
    assert lost == 0, f"{lost} isolated cells out of {seen} lost their core at zoom {zoom}"


@pytest.mark.parametrize("zoom", [7, 8])
def test_an_isolated_peak_keeps_its_core_in_the_pixels_of_the_edge_of_a_tile(zoom: int) -> None:
    """A pixel of the first or last row or column of a tile has a neighbour on one side only: its size is read on that
    side, and its box is the same as that of a pixel in the middle of the tile."""
    tx, ty, _, _ = place_in_tile(48.58, 7.75, zoom)
    _, _, fx, fy = _pixel_centres_in_cells(METROPOLE, zoom, tx, ty)
    last = TILE - 1
    edges = {
        "left": [(k, 0) for k in range(8, last - 7)],
        "right": [(k, last) for k in range(8, last - 7)],
        "top": [(0, k) for k in range(8, last - 7)],
        "bottom": [(last, k) for k in range(8, last - 7)],
    }
    cells: list[tuple[int, int]] = []
    pixels: list[tuple[int, int]] = []
    for side, edge in edges.items():
        found = 0
        for i, j in edge:
            # The two steps of the pixel, east and south, read on the side where it has a neighbour.
            jn, im = (j + 1 if j < last else j - 1), (i + 1 if i < last else i - 1)
            ux, uy = (fx[i, jn] - fx[i, j]) * (jn - j), (fy[i, jn] - fy[i, j]) * (jn - j)
            vx, vy = (fx[im, j] - fx[i, j]) * (im - i), (fy[im, j] - fy[i, j]) * (im - i)
            det = ux * vy - uy * vx
            for row in range(int(fy[i, j]) - 1, int(fy[i, j]) + 2):
                for col in range(int(fx[i, j]) - 1, int(fx[i, j]) + 2):
                    dx, dy = col + 0.5 - fx[i, j], row + 0.5 - fy[i, j]
                    a, b = (dx * vy - dy * vx) / det, (dy * ux - dx * uy) / det  # the centre of the cell, in pixels
                    # Inside the box of the pixel, and far enough from its centre for the cone alone not to reach the class.
                    inside_only_the_box = 0.30 <= abs(a) <= 0.47 and 0.30 <= abs(b) <= 0.47
                    if inside_only_the_box and all(max(abs(row - r), abs(col - c)) >= 12 for r, c in cells):
                        cells.append((row, col))
                        pixels.append((i, j))
                        found += 1
            if found >= 4:
                break
        assert found >= 4, f"only {found} cells to test on the {side} edge of the tile"
    classes = np.zeros((SIZE, SIZE), dtype=np.uint8)
    for row, col in cells:
        classes[row, col] = 9
    image = read_png(tile_png(RadarFrame(end=END, classes=classes), zoom, tx, ty))
    assert [int(image[i, j]) for i, j in pixels] == [9] * len(pixels)


@pytest.mark.parametrize("zoom", [8, 9, 10])
def test_a_weak_isolated_cell_never_wets_a_dry_pixel_smaller_than_a_cell(zoom: int) -> None:
    """Rain is never drawn where none is measured: when a pixel is smaller than a cell, an isolated cell of a low class whose
    centre sits where four dry pixels meet stays invisible, as it does without the peak rule."""
    from app.radar_grid import _sample_bilinear

    place = (42.70, 2.90)  # far south: at zoom 8 a pixel is nearly as wide as a cell
    tx, ty, _, _ = place_in_tile(*place, zoom)
    px, py, fx, fy = _pixel_centres_in_cells(METROPOLE, zoom, tx, ty)
    cx = (fx[:-1, :-1] + fx[:-1, 1:] + fx[1:, :-1] + fx[1:, 1:]) / 4.0
    cy = (fy[:-1, :-1] + fy[:-1, 1:] + fy[1:, :-1] + fy[1:, 1:]) / 4.0
    inner = np.zeros(cx.shape, dtype=bool)
    inner[8:-8, 8:-8] = True
    cells, corners = _isolated_cells_at(cx, cy, inner)
    assert len(cells) >= 5
    for cls in (2, 3, 5):
        classes = np.zeros((SIZE, SIZE), dtype=np.uint8)
        for row, col in cells:
            classes[row, col] = cls
        plain, _ = _sample_bilinear(classes, METROPOLE, px, py, preserve_peaks=False)
        image = read_png(tile_png(RadarFrame(end=END, classes=classes), zoom, tx, ty))
        assert np.array_equal(image > 0, plain > 0), f"the wet surface of class {cls} cells changed at zoom {zoom}"
        if zoom == 8 and cls == 2:  # the case that tests something: the four pixels around the cell are dry
            assert all(int(plain[i : i + 2, j : j + 2].max()) == 0 for i, j in corners)
