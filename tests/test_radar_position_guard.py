"""Position, axis-orientation, log-interpolation, and prime-meridian guards for radar tiles.

These tests lock the geometry and bilinear intensity rules of ``app/radar_grid.py`` and
``app/radar_world.py`` so that half-cell shifts, flipped axes, linear interpolation, or a wrong
origin meridian fail immediately. Reference coordinates for the prime-meridian tests are computed
independently from the projection definitions instead of calling ``project`` / ``project_opera``.
"""

from __future__ import annotations

import math
import struct
import zlib
from datetime import UTC, datetime

import numpy as np
import pytest

from app.radar_grid import (
    METROPOLE,
    PIXEL_M,
    TILE,
    RadarArea,
    RadarFrame,
    sample_classes,
    tile_png,
)
from app.radar_world import EUROPE

END = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
PARIS = (48.8566, 2.3522)
CENTRAL_EUROPE = (50.0, 12.0)

# Independent WGS84 ellipsoid constants and projection definitions (from EXPECTED_PROJ / ODIM metadata).
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E = math.sqrt(2.0 * _WGS84_F - _WGS84_F * _WGS84_F)


def _decode_png(png: bytes) -> np.ndarray:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, size = 8, b"", None
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        kind, body = png[pos + 4 : pos + 8], png[pos + 8 : pos + 8 + length]
        if kind == b"IHDR":
            size = struct.unpack(">II", body[:8])
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    assert size is not None
    width, height = size
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, width + 1)
    assert not rows[:, 0].any()
    return rows[:, 1:]


def _place_in_tile(lat: float, lon: float, z: int) -> tuple[int, int, int, int]:
    """Return ``(tx, ty, px, py)`` in the Web Mercator tile pyramid for ``(lat, lon)``."""
    n = 2**z
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return int(fx), int(fy), int((fx % 1.0) * TILE), int((fy % 1.0) * TILE)


def _tile_pixel_lonlat(z: int, tx: int, ty: int, px: int, py: int) -> tuple[float, float]:
    n = 2**z
    lon = (tx + (px + 0.5) / TILE) / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ty + (py + 0.5) / TILE) / n))))
    return lon, lat


def _invert_project(area: RadarArea, px: float, py: float, lat_guess: float, lon_guess: float) -> tuple[float, float]:
    """Invert ``area.project(lat, lon)`` numerically with 2D Newton iterations (< 1e-9 deg)."""
    lat, lon = lat_guess, lon_guess
    eps = 1e-6
    for _ in range(30):
        x0, y0 = area.project(lat, lon)
        dx, dy = float(x0) - px, float(y0) - py
        if max(abs(dx), abs(dy)) < 1e-4:
            return lat, lon
        x_lat, y_lat = area.project(lat + eps, lon)
        x_lon, y_lon = area.project(lat, lon + eps)
        j00, j01 = (float(x_lat) - float(x0)) / eps, (float(x_lon) - float(x0)) / eps
        j10, j11 = (float(y_lat) - float(y0)) / eps, (float(y_lon) - float(y0)) / eps
        det = j00 * j11 - j01 * j10
        assert abs(det) > 0.0
        lat -= (j11 * dx - j01 * dy) / det
        lon -= (-j10 * dx + j00 * dy) / det
    raise AssertionError(f"Newton inversion did not converge for {area.slug} ({px}, {py})")


def _independent_metropole_xy(lat: float, lon: float) -> tuple[float, float]:
    """Reference polar stereographic projection (+lat_0=90 +lon_0=0 +lat_ts=45 +x_0=619652.07 +y_0=5262818.34)."""
    def t_fn(phi: float) -> float:
        s = math.sin(phi)
        return math.tan(math.pi / 4.0 - phi / 2.0) / (((1.0 - _WGS84_E * s) / (1.0 + _WGS84_E * s)) ** (_WGS84_E / 2.0))

    phi_c = math.radians(45.0)
    m_c = math.cos(phi_c) / math.sqrt(1.0 - (_WGS84_E * math.sin(phi_c)) ** 2)
    rho = _WGS84_A * m_c * t_fn(math.radians(lat)) / t_fn(phi_c)
    lam = math.radians(lon)
    return 619652.07 + rho * math.sin(lam), 5262818.34 - rho * math.cos(lam)


def _cell_of(area: RadarArea, lat: float, lon: float) -> tuple[int, int]:
    px, py = area.project(lat, lon)
    return int((area.top_m - float(py)) // area.pixel_m), int(float(px) // area.pixel_m)


# -------------------------------------------------------------------------------------- 1. Half-cell shift & edges


@pytest.mark.parametrize(("area", "anchor"), [(METROPOLE, PARIS), (EUROPE, CENTRAL_EUROPE)])
def test_isolated_cell_peaks_at_exact_cell_center_and_is_symmetric(area: RadarArea, anchor: tuple[float, float]) -> None:
    r0, c0 = _cell_of(area, *anchor)
    classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    classes[r0, c0] = 9
    frame = RadarFrame(end=END, classes=classes, area=area)

    # Exact center must return the unattenuated cell class (removing -0.5 drops it to class 3).
    c_lat, c_lon = _invert_project(area, (c0 + 0.5) * area.pixel_m, area.top_m - (r0 + 0.5) * area.pixel_m, *anchor)
    out, inside = sample_classes(frame, 10, np.array([[c_lon]]), np.array([[c_lat]]))
    assert bool(inside[0, 0]) and int(out[0, 0]) == 9

    # Horizontal symmetry around center catches an X-only half-cell shift.
    wl_lat, wl_lon = _invert_project(area, (c0 + 0.25) * area.pixel_m, area.top_m - (r0 + 0.5) * area.pixel_m, *anchor)
    wr_lat, wr_lon = _invert_project(area, (c0 + 0.75) * area.pixel_m, area.top_m - (r0 + 0.5) * area.pixel_m, *anchor)
    left, _ = sample_classes(frame, 10, np.array([[wl_lon]]), np.array([[wl_lat]]))
    right, _ = sample_classes(frame, 10, np.array([[wr_lon]]), np.array([[wr_lat]]))
    assert int(left[0, 0]) == int(right[0, 0]) and int(left[0, 0]) > 0

    # Vertical symmetry around center catches a Y-only half-cell shift.
    wt_lat, wt_lon = _invert_project(area, (c0 + 0.5) * area.pixel_m, area.top_m - (r0 + 0.25) * area.pixel_m, *anchor)
    wb_lat, wb_lon = _invert_project(area, (c0 + 0.5) * area.pixel_m, area.top_m - (r0 + 0.75) * area.pixel_m, *anchor)
    top, _ = sample_classes(frame, 10, np.array([[wt_lon]]), np.array([[wt_lat]]))
    bottom, _ = sample_classes(frame, 10, np.array([[wb_lon]]), np.array([[wb_lat]]))
    assert int(top[0, 0]) == int(bottom[0, 0]) and int(top[0, 0]) > 0


@pytest.mark.parametrize(("area", "anchor"), [(METROPOLE, PARIS), (EUROPE, CENTRAL_EUROPE)])
def test_isolated_cell_centroid_in_rendered_tile_matches_cell_center(area: RadarArea, anchor: tuple[float, float]) -> None:
    r0, c0 = _cell_of(area, *anchor)
    classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    classes[r0, c0] = 9
    frame = RadarFrame(end=END, classes=classes, area=area)

    c_lat, c_lon = _invert_project(area, (c0 + 0.5) * area.pixel_m, area.top_m - (r0 + 0.5) * area.pixel_m, *anchor)
    tx, ty, _, _ = _place_in_tile(c_lat, c_lon, 10)

    sum_w = sum_fx = sum_fy = 0.0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            img = _decode_png(tile_png(frame, 10, tx + dx, ty + dy))
            ys, xs = np.nonzero(img > 0)
            for py, px in zip(ys.tolist(), xs.tolist(), strict=True):
                w = float(img[py, px])
                lon, lat = _tile_pixel_lonlat(10, tx + dx, ty + dy, px, py)
                p_x, p_y = area.project(lat, lon)
                sum_w += w
                sum_fx += w * (float(p_x) / area.pixel_m)
                sum_fy += w * ((area.top_m - float(p_y)) / area.pixel_m)

    assert sum_w > 0.0
    assert abs(sum_fx / sum_w - (c0 + 0.5)) < 0.20
    assert abs(sum_fy / sum_w - (r0 + 0.5)) < 0.20


def test_half_cell_edges_are_inside_and_keep_border_class() -> None:
    area = METROPOLE
    classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    classes[0, :] = 7
    classes[-1, :] = 7
    classes[:, 0] = 7
    classes[:, -1] = 7
    frame = RadarFrame(end=END, classes=classes, area=area)

    edge_points = [
        (0.2, area.rows / 2.0, 46.0, -7.0),
        (area.cols - 0.2, area.rows / 2.0, 46.0, 14.0),
        (area.cols / 2.0, 0.2, 53.0, 4.0),
        (area.cols / 2.0, area.rows - 0.2, 38.0, 4.0),
    ]
    for fx, fy, lat_g, lon_g in edge_points:
        lat, lon = _invert_project(area, fx * area.pixel_m, area.top_m - fy * area.pixel_m, lat_g, lon_g)
        out, inside = sample_classes(frame, 10, np.array([[lon]]), np.array([[lat]]))
        assert bool(inside[0, 0]), f"edge point (fx={fx}, fy={fy}) treated as outside"
        assert int(out[0, 0]) == 7, f"edge point (fx={fx}, fy={fy}) got class {int(out[0, 0])}"


# -------------------------------------------------------------------------------------- 2. Axis orientation


@pytest.mark.parametrize(("area", "anchor"), [(METROPOLE, PARIS), (EUROPE, CENTRAL_EUROPE)])
def test_cardinal_directions_are_not_flipped(area: RadarArea, anchor: tuple[float, float]) -> None:
    r0, c0 = _cell_of(area, *anchor)
    half = 24 if area is METROPOLE else 12
    offset = 36 if area is METROPOLE else 18
    classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    # North (smaller row) = 2, South (larger row) = 4, East (larger col) = 6, West (smaller col) = 8.
    classes[r0 - offset - half : r0 - offset + half, c0 - half : c0 + half] = 2
    classes[r0 + offset - half : r0 + offset + half, c0 - half : c0 + half] = 4
    classes[r0 - half : r0 + half, c0 + offset - half : c0 + offset + half] = 6
    classes[r0 - half : r0 + half, c0 - offset - half : c0 - offset + half] = 8
    frame = RadarFrame(end=END, classes=classes, area=area)

    targets = [
        ("north", r0 - offset, c0, 2),
        ("south", r0 + offset, c0, 4),
        ("east", r0, c0 + offset, 6),
        ("west", r0, c0 - offset, 8),
    ]
    tx_c, ty_c, px_c, py_c = _place_in_tile(*anchor, 8)
    for label, rt, ct, expected in targets:
        lat, lon = _invert_project(area, (ct + 0.5) * area.pixel_m, area.top_m - (rt + 0.5) * area.pixel_m, *anchor)
        tx, ty, px, py = _place_in_tile(lat, lon, 8)
        img = _decode_png(tile_png(frame, 8, tx, ty))
        assert int(img[py, px]) == expected, f"{area.slug} {label}: expected {expected}, got {int(img[py, px])}"
        global_dx = (tx - tx_c) * TILE + (px - px_c)
        global_dy = (ty - ty_c) * TILE + (py - py_c)
        if label == "north":
            assert global_dy < 0
        elif label == "south":
            assert global_dy > 0
        elif label == "east":
            assert global_dx > 0
        elif label == "west":
            assert global_dx < 0


# -------------------------------------------------------------------------------------- 3. Log vs linear interpolation


def test_bilinear_interpolation_uses_log_scale_not_linear() -> None:
    area = METROPOLE
    r0, c0 = _cell_of(area, *PARIS)

    # Step from class 0 (dry) to class 9 (80 mm/h):
    # log1p(10*R) at wx=0.25/0.50/0.75 -> ~0.43/2.73/15.0 mm/h -> classes [1, 4, 6]
    # (linear mm/h would give ~20/40/60 mm/h -> classes [7, 8, 8]).
    classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    classes[:, c0:] = 9
    frame = RadarFrame(end=END, classes=classes, area=area)
    actual_09 = []
    for wx in (0.25, 0.50, 0.75):
        fx = (c0 - 0.5) + wx
        lat, lon = _invert_project(area, fx * PIXEL_M, area.top_m - (r0 + 0.5) * PIXEL_M, *PARIS)
        out, inside = sample_classes(frame, 10, np.array([[lon]]), np.array([[lat]]))
        assert bool(inside[0, 0])
        actual_09.append(int(out[0, 0]))
    assert actual_09 == [1, 4, 6]

    # Step from class 1 (0.25 mm/h) to class 8 (45.2 mm/h) at midpoint wx=0.5:
    # log1p(10*R) -> ~3.88 mm/h -> class 4 (linear mm/h -> ~22.7 mm/h -> class 7).
    classes_18 = np.ones((area.rows, area.cols), dtype=np.uint8)
    classes_18[:, c0:] = 8
    frame_18 = RadarFrame(end=END, classes=classes_18, area=area)
    lat_mid, lon_mid = _invert_project(area, c0 * PIXEL_M, area.top_m - (r0 + 0.5) * PIXEL_M, *PARIS)
    out_18, _ = sample_classes(frame_18, 10, np.array([[lon_mid]]), np.array([[lat_mid]]))
    assert int(out_18[0, 0]) == 4


# -------------------------------------------------------------------------------------- 4. Prime meridian (independent)


def test_metropole_origin_meridian_is_zero_degrees_independent_of_project() -> None:
    # At (45 N, 0 E): x = x_0 = 619652.07 m, rho(45) = a * m_c -> exact independent (row, col).
    for lat, lon in ((45.0, 0.0), (48.57, 7.75)):
        px_ref, py_ref = _independent_metropole_xy(lat, lon)
        col_ref = int(px_ref // PIXEL_M)
        row_ref = int((METROPOLE.top_m - py_ref) // PIXEL_M)
        classes = np.zeros((METROPOLE.rows, METROPOLE.cols), dtype=np.uint8)
        classes[row_ref - 1 : row_ref + 2, col_ref - 1 : col_ref + 2] = 9
        frame = RadarFrame(end=END, classes=classes, area=METROPOLE)
        tx, ty, px, py = _place_in_tile(lat, lon, 10)
        img = _decode_png(tile_png(frame, 10, tx, ty))
        assert int(img[py, px]) == 9, f"METROPOLE ({lat}, {lon}): expected 9 at tile pixel, got {int(img[py, px])}"


def test_opera_origin_meridian_is_ten_degrees_east_independent_of_project() -> None:
    # By definition of OPERA's LAEA projection (+lat_0=55 +lon_0=10 +x_0=1950000 +y_0=-2100000),
    # (55.0 N, 10.0 E) maps strictly to x = 1950000 m, y_laea = -2100000 m -> col = 1950, row = 2100.
    col_ref, row_ref = 1950, 2100
    classes = np.zeros((EUROPE.rows, EUROPE.cols), dtype=np.uint8)
    classes[row_ref - 1 : row_ref + 2, col_ref - 1 : col_ref + 2] = 9
    frame = RadarFrame(end=END, classes=classes, area=EUROPE)
    tx, ty, px, py = _place_in_tile(55.0, 10.0, 10)
    img = _decode_png(tile_png(frame, 10, tx, ty))
    assert int(img[py, px]) == 9, f"OPERA (55.0, 10.0): expected 9 at tile pixel, got {int(img[py, px])}"
