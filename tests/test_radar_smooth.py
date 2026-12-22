"""Le rendu continu (`style=smooth`) des tuiles de pluie : couleurs exactes aux seuils, mêmes pixels mouillés que les classes."""

from __future__ import annotations

import os
import struct
import zlib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from app.collectors.grib2 import LatLonGrid
from app.collectors.radar import RadarStore
from app.piaf_grid import piaf_tile_png
from app.radar_grid import (
    AREAS,
    METROPOLE,
    NODATA,
    TRANSPARENT_TILE,
    UNDETECT,
    RadarArea,
    RadarFrame,
    _sample_bilinear,
    encode_acrr,
    legend,
    sample_classes,
    sample_smooth,
    tile_lonlat,
    tile_png,
)
from app.radar_merge import FranceCoverage, merged_classes, merged_smooth, merged_tile_png
from app.radar_scale import (
    CLASS_START,
    CLASS_TO_CODE,
    CLASS_TO_LOG,
    CODE_LOG_LEVELS,
    CODE_TO_CLASS,
    CODE_TO_LOG,
    CODES,
    EDGE_FULL,
    LOG_THRESHOLDS,
    PALETTE,
    SMOOTH_INDEX,
    SMOOTH_PALETTE,
    THRESHOLDS_MM_H,
    codes_from_mm_h,
)
from app.radar_world import DBZ_LEVELS, EUROPE, GEOMET_COLORS, MIN_DBZ, NORTH_AMERICA, encode_dbzh, encode_geomet
from tests.test_radar import place_in_tile, read_png

END = datetime(2026, 12, 20, 12, tzinfo=UTC)
# Loin du méridien central, la grille est tournée : Paris seul ne suffit pas.
CITIES = {"Paris": (48.8566, 2.3522), "Strasbourg": (48.5734, 7.7521), "Ajaccio": (41.9192, 8.7386), "Brest": (48.3904, -4.4861)}


def rainy_codes(shape: tuple[int, int], seed: int = 3) -> np.ndarray:
    """Une image réaliste pour l'essentiel : zones de pluie de toutes les intensités, mailles isolées, beaucoup de sec."""
    rng = np.random.default_rng(seed)
    coarse = rng.random((shape[0] // 8 + 1, shape[1] // 8 + 1))
    field = np.kron(coarse, np.ones((8, 8)))[: shape[0], : shape[1]] * rng.uniform(0.6, 1.0, shape)
    mm_h = np.where(field > 0.55, 0.05 * np.exp((field - 0.55) * 18.0), 0.0)
    mm_h[rng.random(shape) < 0.002] = 90.0
    return codes_from_mm_h(mm_h.astype(np.float32))


def rainy_frame(area: RadarArea = METROPOLE) -> RadarFrame:
    return RadarFrame(end=END, codes=rainy_codes((area.rows, area.cols)), area=area)


@pytest.fixture(scope="module")
def france() -> RadarFrame:
    return rainy_frame()


@pytest.fixture(scope="module")
def europe() -> RadarFrame:
    return rainy_frame(EUROPE)


def rgba(png: bytes) -> np.ndarray:
    """Les pixels RVBA d'un PNG indexé, lus avec sa propre palette."""
    tables: dict[bytes, bytes] = {}
    pos = 8
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        tables[png[pos + 4 : pos + 8]] = png[pos + 8 : pos + 8 + length]
        pos += 12 + length
    colours = np.frombuffer(tables[b"PLTE"], dtype=np.uint8).reshape(-1, 3)
    alpha = np.frombuffer(tables[b"tRNS"], dtype=np.uint8)
    index = read_png(png)
    return np.dstack([colours[index], alpha[index]])


# ------------------------------------------------------------------------------------------------ échelle


def test_every_threshold_opens_a_code_and_no_code_straddles_two_classes() -> None:
    assert CODES == 241 and SMOOTH_INDEX.max() == len(SMOOTH_PALETTE) - 1 < 256
    samples = np.concatenate([[0.0, 0.0999], np.geomspace(0.1, 300.0, 20_000), THRESHOLDS_MM_H]).astype(np.float32)
    expected = np.searchsorted(np.asarray(THRESHOLDS_MM_H, dtype=np.float32), samples, side="right")
    assert np.array_equal(CODE_TO_CLASS[codes_from_mm_h(samples)], expected)
    assert np.array_equal(codes_from_mm_h(np.asarray(THRESHOLDS_MM_H, dtype=np.float32)), CLASS_START[1:])
    # Une maille relue au centre de sa case garde son code
    assert np.array_equal(np.searchsorted(CODE_LOG_LEVELS, CODE_TO_LOG[1:], side="right"), np.arange(1, CODES))
    assert np.array_equal(CODE_TO_CLASS[CLASS_TO_CODE], np.arange(10))


def test_every_raw_radar_value_keeps_the_class_it_had() -> None:
    raw = np.arange(65536, dtype=np.uint16)
    expected = np.searchsorted(np.asarray(THRESHOLDS_MM_H, dtype=np.float32), raw.astype(np.float32) * (0.01 * 12.0), side="right")
    expected[raw >= UNDETECT] = 0
    codes = encode_acrr(raw)
    assert np.array_equal(CODE_TO_CLASS[codes], expected)
    assert codes[UNDETECT] == 0 and codes[NODATA] == 0  # sec et sans mesure : transparents tous les deux, comme avant


def test_opera_and_geomet_values_keep_the_class_they_had() -> None:
    dbz = np.linspace(-10.0, 70.0, 40_001)
    expected = np.searchsorted(DBZ_LEVELS[CLASS_START[1:] - 1], dbz, side="right")
    expected[dbz < MIN_DBZ] = 0
    assert np.array_equal(CODE_TO_CLASS[encode_dbzh(dbz)], expected)
    pixels = np.array([[(*rgb, 255) for rgb, _ in GEOMET_COLORS]], dtype=np.uint8)
    codes, coloured, unknown = encode_geomet(pixels)
    minimums = np.array([minimum for _, minimum in GEOMET_COLORS])
    assert np.array_equal(CODE_TO_CLASS[codes[0]], np.searchsorted(np.asarray(THRESHOLDS_MM_H), minimums, side="right"))
    assert (coloured, unknown) == (len(GEOMET_COLORS), 0)


def test_colours_are_those_of_the_legend_at_each_threshold() -> None:
    for start, entry, colour in zip(CLASS_START[1:], legend(), PALETTE[1:], strict=True):
        shown = SMOOTH_PALETTE[SMOOTH_INDEX[EDGE_FULL, start]]
        assert shown == colour and "#%02x%02x%02x" % shown[:3] == entry["color"]
    # Entre deux seuils, chaque canal reste entre les deux couleurs de la légende
    for code in range(1, CODES):
        cls = int(CODE_TO_CLASS[code])
        low, high = np.array(PALETTE[cls]), np.array(PALETTE[min(cls + 1, 9)])
        for index in SMOOTH_INDEX[:, code]:
            colour = np.array(SMOOTH_PALETTE[index])
            assert (colour[:3] >= np.minimum(low, high)[:3]).all() and (colour[:3] <= np.maximum(low, high)[:3]).all()
    assert not SMOOTH_INDEX[:, 0].any() and SMOOTH_PALETTE[0] == (0, 0, 0, 0)


@pytest.mark.parametrize("threshold", THRESHOLDS_MM_H)
def test_a_uniform_rain_at_a_threshold_has_the_colour_of_the_legend(threshold: float) -> None:
    codes = np.full((METROPOLE.rows, METROPOLE.cols), codes_from_mm_h(np.array([threshold], dtype=np.float32))[0], dtype=np.uint8)
    frame = RadarFrame(end=END, codes=codes)
    for zoom in (5, 9):
        x, y, px, py = place_in_tile(*CITIES["Paris"], zoom)
        assert tuple(rgba(tile_png(frame, zoom, x, y, "smooth"))[py, px]) == PALETTE[1 + THRESHOLDS_MM_H.index(threshold)]


# ------------------------------------------------------------------------------------------------ zone mouillée


def test_nothing_is_drawn_under_the_first_threshold() -> None:
    raw = np.zeros((METROPOLE.rows, METROPOLE.cols), dtype=np.uint16)
    assert not encode_acrr(raw).any()
    grid = LatLonGrid(values=np.full((400, 400), 0.0999 / 12, dtype=np.float32), lat0=47.0, lon0=1.0, dlat=0.01, dlon=0.01)
    for zoom in range(3, 11):
        x, y, _, _ = place_in_tile(*CITIES["Paris"], zoom)
        assert tile_png(RadarFrame(end=END, codes=encode_acrr(raw)), zoom, x, y, "smooth") == TRANSPARENT_TILE
        assert piaf_tile_png(grid, zoom, x, y, "smooth") == TRANSPARENT_TILE


@pytest.mark.parametrize("city", CITIES)
@pytest.mark.parametrize("zoom", range(3, 11))
def test_the_wet_pixels_are_those_of_the_classes(france: RadarFrame, zoom: int, city: str) -> None:
    x, y, _, _ = place_in_tile(*CITIES[city], zoom)
    classes, smooth = rgba(tile_png(france, zoom, x, y)), rgba(tile_png(france, zoom, x, y, "smooth"))
    assert 0 < (classes[..., 3] > 0).mean() < 1
    assert np.array_equal(classes[..., 3] > 0, smooth[..., 3] > 0)


@pytest.mark.parametrize("area", [EUROPE, NORTH_AMERICA, AREAS["antilles"]], ids=lambda area: area.slug)
def test_the_wet_pixels_are_the_same_in_the_other_areas(area: RadarArea) -> None:
    frame = rainy_frame(area)
    west, south, east, north = area.bounds
    for zoom in (4, 6, 8):
        x, y, _, _ = place_in_tile((south + north) / 2, (west + east) / 2, zoom)
        classes, smooth = read_png(tile_png(frame, zoom, x, y)), read_png(tile_png(frame, zoom, x, y, "smooth"))
        assert classes.any() and np.array_equal(classes > 0, smooth > 0)


def test_wide_views_keep_the_strongest_value_of_each_block(france: RadarFrame) -> None:
    for zoom in (3, 4, 5, 6):
        x, y, _, _ = place_in_tile(*CITIES["Paris"], zoom)
        lon, lat = tile_lonlat(zoom, x, y)
        classes, _ = sample_classes(france, zoom, lon, lat)
        sample = sample_smooth(france, zoom, lon, lat)
        assert sample.edge is None and np.array_equal(CODE_TO_CLASS[sample.codes], classes)


# ------------------------------------------------------------------------------------------------ bord et pics


def test_the_edge_fades_inside_the_wet_area_and_not_the_middle_of_a_weak_cell() -> None:
    codes = np.zeros((METROPOLE.rows, METROPOLE.cols), dtype=np.uint8)
    row, col = 1700, 1700
    codes[row, col] = 1  # 0,1 mm/h, la plus faible pluie dessinée
    frame = RadarFrame(end=END, codes=codes)
    centre = np.array([[(col + 0.5) * 500.0]]), np.array([[METROPOLE.top_m - (row + 0.5) * 500.0]])
    area = RadarArea("plan", "", METROPOLE.rows, METROPOLE.cols, METROPOLE.bounds, 46.5, lambda lat, lon: (lon, lat), ())
    frame.area = area
    sample = sample_smooth(frame, 10, centre[0], centre[1])
    assert SMOOTH_PALETTE[SMOOTH_INDEX[sample.edge[0, 0], sample.codes[0, 0]]] == PALETTE[1]
    walk = sample_smooth(frame, 10, centre[0] + np.arange(0.0, 260.0, 10.0)[None, :], centre[1])
    alphas = [SMOOTH_PALETTE[i][3] for i in SMOOTH_INDEX[walk.edge, walk.codes][0]]
    assert alphas == sorted(alphas, reverse=True) and alphas[0] == PALETTE[1][3] and alphas[-1] == 0 and len(set(alphas)) >= 4


@pytest.mark.parametrize("zoom", [7, 8, 9, 10])
@pytest.mark.parametrize("city", ["Paris", "Strasbourg", "Brest"])
def test_an_isolated_shower_keeps_its_peak(zoom: int, city: str) -> None:
    x_m, y_m = METROPOLE.project(*CITIES[city])
    row, col = int((METROPOLE.top_m - y_m) // 500), int(x_m // 500)
    codes = np.zeros((METROPOLE.rows, METROPOLE.cols), dtype=np.uint8)
    codes[row, col] = 200  # 32 à 64 mm/h
    x, y, _, _ = place_in_tile(*CITIES[city], zoom)
    shown = np.concatenate(
        [rgba(tile_png(RadarFrame(end=END, codes=codes), zoom, x + dx, y + dy, "smooth")).reshape(-1, 4) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    )
    assert (shown == np.array(SMOOTH_PALETTE[SMOOTH_INDEX[EDGE_FULL, 200]])).all(axis=1).any()


def test_the_class_tiles_are_what_a_plain_class_image_gives() -> None:
    """`vigie-api` relit les couleurs de ces tuiles : garder des codes ne doit pas en changer un pixel."""
    codes = rainy_codes((METROPOLE.rows, METROPOLE.cols), seed=9)
    frame = RadarFrame(end=END, codes=codes)
    classes = CODE_TO_CLASS[codes]
    x, y, _, _ = place_in_tile(*CITIES["Paris"], 9)
    lon, lat = tile_lonlat(9, x, y)
    px, py = METROPOLE.project(lat, lon)
    plain, _ = _sample_bilinear(classes, METROPOLE, px, py, pixel_grid=True)
    assert np.array_equal(read_png(tile_png(frame, 9, x, y)), plain) and set(np.unique(plain)) == set(range(10))
    assert CLASS_TO_LOG[1] > LOG_THRESHOLDS[0]


# ------------------------------------------------------------------------------------------------ PIAF, fusion, fichiers


@pytest.mark.parametrize("zoom", range(3, 11))
def test_a_piaf_tile_has_the_same_wet_pixels_and_the_same_classes(zoom: int) -> None:
    rng = np.random.default_rng(5)
    values = np.where(rng.random((700, 700)) > 0.6, rng.gamma(0.5, 0.4, (700, 700)), 0.0).astype(np.float32)
    values[:20, :20] = np.nan
    grid = LatLonGrid(values=values, lat0=44.0, lon0=0.0, dlat=0.01, dlon=0.01)
    x, y, _, _ = place_in_tile(47.5, 3.5, zoom)
    classes, smooth = read_png(piaf_tile_png(grid, zoom, x, y)), read_png(piaf_tile_png(grid, zoom, x, y, "smooth"))
    assert classes.any() and np.array_equal(classes > 0, smooth > 0)
    # Même valeur interpolée des deux côtés : la couleur est toujours celle d'un code de la classe montrée
    for cls in range(1, 10):
        allowed = np.unique(SMOOTH_INDEX[:, CODE_TO_CLASS == cls])
        assert np.isin(smooth[classes == cls], allowed).all()


@pytest.mark.parametrize("zoom", [4, 5, 6, 7, 8])
def test_the_merged_tile_has_the_same_wet_pixels(europe: RadarFrame, france: RadarFrame, zoom: int) -> None:
    mask = np.zeros((METROPOLE.rows, METROPOLE.cols), dtype=bool)
    mask[600:2600, 600:2600] = True
    coverage = FranceCoverage.from_mask(mask)
    for city in ("Paris", "Strasbourg", "Brest"):
        x, y, _, _ = place_in_tile(*CITIES[city], zoom)
        classes, _ = merged_classes(europe, france, coverage, zoom, x, y)
        sample = merged_smooth(europe, france, coverage, zoom, x, y)
        assert classes.any() and np.array_equal(classes > 0, sample.codes > 0)
        assert np.array_equal(read_png(merged_tile_png(europe, france, coverage, zoom, x, y, "smooth")) > 0, classes > 0)
    # Une seule source, ou pas de couverture connue : la source telle quelle
    assert merged_tile_png(None, france, coverage, zoom, x, y, "smooth") == tile_png(france, zoom, x, y, "smooth")
    assert merged_tile_png(europe, france, None, zoom, x, y, "smooth") == tile_png(europe, zoom, x, y, "smooth")
    assert merged_tile_png(None, None, coverage, zoom, x, y, "smooth") == TRANSPARENT_TILE


def test_images_kept_before_the_codes_are_still_read(tmp_path: Path) -> None:
    area = AREAS["antilles"]
    store = RadarStore(tmp_path, keep_seconds=3600, area=area)
    epoch = int(END.timestamp())
    classes = (np.arange(area.rows * area.cols) % 10).astype(np.uint8).reshape(area.rows, area.cols)
    (tmp_path / f"{epoch}.rz").write_bytes(zlib.compress(classes.tobytes(), 1))
    old = store.load(epoch)
    assert old is not None and np.array_equal(old.classes, classes)
    codes = rainy_codes((area.rows, area.cols))
    store.save(RadarFrame(end=END, codes=codes, area=area))
    fresh = RadarStore(tmp_path, keep_seconds=3600, area=area).load(epoch)
    assert fresh is not None and np.array_equal(fresh.codes, codes)
    # Des codes sans leur entête ne sont pas des classes : l'image est refusée, pas mal coloriée
    (tmp_path / f"{epoch}.rz").write_bytes(zlib.compress(np.full(classes.shape, 200, dtype=np.uint8).tobytes(), 1))
    os.utime(tmp_path / f"{epoch}.rz", ns=(1, 1))
    assert RadarStore(tmp_path, keep_seconds=3600, area=area).load(epoch) is None
