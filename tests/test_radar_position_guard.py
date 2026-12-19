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
    ANTILLES,
    METROPOLE,
    TILE,
    RadarArea,
    RadarFrame,
    pool_factor,
    sample_classes,
    tile_lonlat,
    tile_png,
)
from app.radar_world import EUROPE

END = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
PARIS = (48.8566, 2.3522)
CENTRAL_EUROPE = (50.0, 12.0)

# Fixed physical grid specifications (never imported from PIXEL_M / top_m so wrong constants cannot cancel out).
_METROPOLE_ROWS = 3472
_METROPOLE_COLS = 3472
_METROPOLE_CELL_M = 500.0
_METROPOLE_TOP_M = 1_736_000.0

_OPERA_ROWS = 4400
_OPERA_COLS = 3800
_OPERA_CELL_M = 1_000.0
_OPERA_TOP_M = 4_400_000.0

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


def test_tile_pixel_centers_include_web_mercator_half_pixel_offset() -> None:
    """Guard Web Mercator half-pixel centering (`(arange(256) + 0.5) / 256` in `_tile_lonlat_1d` / `tile_lonlat`),
    both directly on coordinates and end-to-end through `tile_png`."""
    z, tx, ty = 10, 518, 352
    lon_grid, lat_grid = tile_lonlat(z, tx, ty)
    for px, py in ((0, 0), (128, 64), (255, 255)):
        lon_ref, lat_ref = _tile_pixel_lonlat(z, tx, ty, px, py)
        assert float(lon_grid[py, px]) == pytest.approx(lon_ref, abs=1e-11)
        assert float(lat_grid[py, px]) == pytest.approx(lat_ref, abs=1e-11)

    # End-to-end through `tile_png`: find a Web Mercator pixel near Paris whose `(px + 0.5)` center lies just right
    # of the log-interpolated class-3/class-4 transition (`wx ~= 0.4554`) on a vertical `0 | 9` step, while `(px + 0.0)`
    # falls left of it (at z=10 one half-pixel is ~50 m = 0.10 radar cell, spanning [0.38, 0.48]).
    fx_row = np.array(
        [_independent_metropole_xy(*_tile_pixel_lonlat(z, tx, ty, col_px, 128)[::-1])[0] / _METROPOLE_CELL_M for col_px in range(TILE)],
        dtype=np.float64,
    )
    # Choose a pixel where fractional `(fx - 0.5) % 1` is in `(0.47, 0.53)` so removing `+0.5` (~-0.10 cell) crosses `0.4554`.
    frac = (fx_row - 0.5) - np.floor(fx_row - 0.5)
    candidates = np.flatnonzero((frac > 0.47) & (frac < 0.53))
    assert len(candidates) > 0
    px_hit = int(candidates[0])
    c_step = int(np.floor(fx_row[px_hit] - 0.5)) + 1

    classes = np.zeros((_METROPOLE_ROWS, _METROPOLE_COLS), dtype=np.uint8)
    classes[:, c_step:] = 9
    frame = RadarFrame(end=END, classes=classes, area=METROPOLE)
    rendered = _decode_png(tile_png(frame, z, tx, ty))
    assert int(rendered[128, px_hit]) == 4


@pytest.mark.parametrize(
    ("area", "cell_m", "top_m", "west_g", "east_g", "north_g", "south_g"),
    [
        (
            METROPOLE,
            _METROPOLE_CELL_M,
            _METROPOLE_TOP_M,
            (46.0, -8.0),
            (46.0, 14.5),
            (53.0, 4.0),
            (38.0, 3.0),
        ),
        (
            EUROPE,
            _OPERA_CELL_M,
            _OPERA_TOP_M,
            (50.0, -18.0),
            (50.0, 38.0),
            (72.0, 10.0),
            (34.0, 10.0),
        ),
    ],
)
def test_inside_and_outside_pairs_on_every_border_of_both_zones(
    area: RadarArea,
    cell_m: float,
    top_m: float,
    west_g: tuple[float, float],
    east_g: tuple[float, float],
    north_g: tuple[float, float],
    south_g: tuple[float, float],
) -> None:
    """Every border (west, east, north, south) of both METROPOLE and EUROPE is bracketed by an inside probe at 0.20 cell
    (must stay inside with class 7: catches shrinking by 0.5 cell) and an outside probe at -0.20 / +0.20 cell beyond the
    border (must be outside and transparent class 0: catches growing coverage by 0.5 cell)."""
    classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    classes[0, :] = 7
    classes[-1, :] = 7
    classes[:, 0] = 7
    classes[:, -1] = 7
    frame = RadarFrame(end=END, classes=classes, area=area)

    mid_x = area.cols / 2.0
    mid_y = area.rows / 2.0
    border_pairs = [
        ("west", (0.20, mid_y), (-0.20, mid_y), west_g),
        ("east", (area.cols - 0.20, mid_y), (area.cols + 0.20, mid_y), east_g),
        ("north", (mid_x, 0.20), (mid_x, -0.20), north_g),
        ("south", (mid_x, area.rows - 0.20), (mid_x, area.rows + 0.20), south_g),
    ]
    for border_name, (fx_in, fy_in), (fx_out, fy_out), guess in border_pairs:
        lat_in, lon_in = _invert_project(area, fx_in * cell_m, top_m - fy_in * cell_m, *guess)
        out_in, inside_in = sample_classes(frame, 10, np.array([[lon_in]]), np.array([[lat_in]]))
        assert bool(inside_in[0, 0]), f"{area.slug} {border_name}: inner point (fx={fx_in}, fy={fy_in}) marked outside"
        assert int(out_in[0, 0]) == 7, f"{area.slug} {border_name}: inner point got class {int(out_in[0, 0])}"

        lat_out, lon_out = _invert_project(area, fx_out * cell_m, top_m - fy_out * cell_m, *guess)
        out_out, inside_out = sample_classes(frame, 10, np.array([[lon_out]]), np.array([[lat_out]]))
        assert not bool(inside_out[0, 0]), f"{area.slug} {border_name}: outer point (fx={fx_out}, fy={fy_out}) leaked inside"
        assert int(out_out[0, 0]) == 0, f"{area.slug} {border_name}: outer point leaked non-zero class {int(out_out[0, 0])}"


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
        lat, lon = _invert_project(area, fx * _METROPOLE_CELL_M, _METROPOLE_TOP_M - (r0 + 0.5) * _METROPOLE_CELL_M, *PARIS)
        out, inside = sample_classes(frame, 10, np.array([[lon]]), np.array([[lat]]))
        assert bool(inside[0, 0])
        actual_09.append(int(out[0, 0]))
    assert actual_09 == [1, 4, 6]

    # Step from class 1 (0.25 mm/h) to class 8 (45.2 mm/h) at midpoint wx=0.5:
    # log1p(10*R) -> ~3.88 mm/h -> class 4 (linear mm/h -> ~22.7 mm/h -> class 7).
    classes_18 = np.ones((area.rows, area.cols), dtype=np.uint8)
    classes_18[:, c0:] = 8
    frame_18 = RadarFrame(end=END, classes=classes_18, area=area)
    lat_mid, lon_mid = _invert_project(area, c0 * _METROPOLE_CELL_M, _METROPOLE_TOP_M - (r0 + 0.5) * _METROPOLE_CELL_M, *PARIS)
    out_18, _ = sample_classes(frame_18, 10, np.array([[lon_mid]]), np.array([[lat_mid]]))
    assert int(out_18[0, 0]) == 4

    # Horizontal step `classes[r0:, :] = 9` (north dry -> south class 9) varying vertical weight `wy`:
    # guards `val = h0 + wy * (h1 - h0)` in `app/radar_grid.py` against linear mm/h interpolation along `wy`.
    classes_y = np.zeros((area.rows, area.cols), dtype=np.uint8)
    classes_y[r0:, :] = 9
    frame_y = RadarFrame(end=END, classes=classes_y, area=area)
    actual_y09 = []
    for wy in (0.25, 0.50, 0.75):
        fy = (r0 - 0.5) + wy
        lat_y, lon_y = _invert_project(area, (c0 + 0.5) * _METROPOLE_CELL_M, _METROPOLE_TOP_M - fy * _METROPOLE_CELL_M, *PARIS)
        out_y, inside_y = sample_classes(frame_y, 10, np.array([[lon_y]]), np.array([[lat_y]]))
        assert bool(inside_y[0, 0])
        actual_y09.append(int(out_y[0, 0]))
    assert actual_y09 == [1, 4, 6]

    classes_y18 = np.ones((area.rows, area.cols), dtype=np.uint8)
    classes_y18[r0:, :] = 8
    frame_y18 = RadarFrame(end=END, classes=classes_y18, area=area)
    lat_ymid, lon_ymid = _invert_project(area, (c0 + 0.5) * _METROPOLE_CELL_M, _METROPOLE_TOP_M - r0 * _METROPOLE_CELL_M, *PARIS)
    out_y18, _ = sample_classes(frame_y18, 10, np.array([[lon_ymid]]), np.array([[lat_ymid]]))
    assert int(out_y18[0, 0]) == 4


@pytest.mark.parametrize(
    ("area", "zoom", "ref_point", "top_m_fixed"),
    [
        (ANTILLES, 7, (16.24, -61.53), 2310 * 500.0),
        (METROPOLE, 6, PARIS, _METROPOLE_TOP_M),
    ],
)
def test_pooled_zoom_block_alignment_uses_floor_not_round(
    area: RadarArea, zoom: int, ref_point: tuple[float, float], top_m_fixed: float
) -> None:
    """Guard the reduced-resolution (`pool_factor == 2`) branch in `sample_classes` / `tile_png`:
    a pooled 2x2 block `(rp, cp)` spans `[cp, cp + 1)` x `[rp, rp + 1)` in 1000 m block units, so replacing
    `np.floor` with `np.round` (half-block shift of 500 m) or transposing/flipping pooled axes fails immediately."""
    assert pool_factor(zoom, area.ref_lat, area.pixel_m) == 2
    block_m = 1000.0  # 2 * 500.0 m fixed literal block size

    # 1. Exact sub-block probing via sample_classes around ref_point (`+0.75` inside vs `-0.25` outside on both X and Y).
    px0, py0 = area.project(*ref_point)
    cp = int(float(px0) // block_m)
    rp = int((top_m_fixed - float(py0)) // block_m)
    classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    classes[2 * rp : 2 * rp + 2, 2 * cp : 2 * cp + 2] = 9
    frame = RadarFrame(end=END, classes=classes, area=area)

    for u_off, v_off, expected in (
        (0.75, 0.50, 9),  # eastern half of block `cp`: `floor` -> `cp` (9), `round` -> `cp + 1` (0)
        (-0.25, 0.50, 0),  # 0.25 block west of `cp`: `floor` -> `cp - 1` (0), `round` -> `cp` (9)
        (0.50, 0.75, 9),  # southern half of block `rp`: `floor` -> `rp` (9), `round` -> `rp + 1` (0)
        (0.50, -0.25, 0),  # 0.25 block north of `rp`: `floor` -> `rp - 1` (0), `round` -> `rp` (9)
    ):
        lat_p, lon_p = _invert_project(
            area,
            (cp + u_off) * block_m,
            top_m_fixed - (rp + v_off) * block_m,
            *ref_point,
        )
        out, inside = sample_classes(frame, zoom, np.array([[lon_p]]), np.array([[lat_p]]))
        assert bool(inside[0, 0])
        assert int(out[0, 0]) == expected

    # 2. End-to-end Web Mercator `tile_png` check at `zoom` (`z=7` on ANTILLES, `z=6` on METROPOLE):
    # find a real pixel center whose fractional block coordinates `(u - floor(u), v - floor(v))` both exceed 0.55.
    n = 2**zoom
    tx = int((ref_point[1] + 180.0) / 360.0 * n)
    ty = int((1.0 - math.asinh(math.tan(math.radians(ref_point[0]))) / math.pi) / 2.0 * n)
    lon_g, lat_g = tile_lonlat(zoom, tx, ty)
    px_g, py_g = area.project(lat_g, lon_g)
    u_g = px_g / block_m
    v_g = (top_m_fixed - py_g) / block_m
    candidates = np.argwhere(
        (u_g >= 2.0)
        & (u_g < area.cols / 2 - 2)
        & (v_g >= 2.0)
        & (v_g < area.rows / 2 - 2)
        & ((u_g - np.floor(u_g)) > 0.55)
        & ((u_g - np.floor(u_g)) < 0.95)
        & ((v_g - np.floor(v_g)) > 0.55)
        & ((v_g - np.floor(v_g)) < 0.95)
    )
    assert len(candidates) > 0
    py_idx, px_idx = (int(v) for v in candidates[0])
    cp_t = int(math.floor(float(u_g[py_idx, px_idx])))
    rp_t = int(math.floor(float(v_g[py_idx, px_idx])))
    tile_classes = np.zeros((area.rows, area.cols), dtype=np.uint8)
    tile_classes[2 * rp_t : 2 * rp_t + 2, 2 * cp_t : 2 * cp_t + 2] = 9
    rendered = _decode_png(tile_png(RadarFrame(end=END, classes=tile_classes, area=area), zoom, tx, ty))
    assert int(rendered[py_idx, px_idx]) == 9


# -------------------------------------------------------------------------------------- 4. Prime meridian & fixed metre references


def test_metropole_fixed_metre_references_and_prime_meridian_without_shared_constants() -> None:
    """Compare METROPOLE projected metres and rendered cell indices against fixed literal metre references (never reusing
    PIXEL_M or METROPOLE.top_m) so resolution mutations (500 -> 1000 m) and tiny meridian shifts (0.002 deg) fail here."""
    assert (METROPOLE.rows, METROPOLE.cols) == (_METROPOLE_ROWS, _METROPOLE_COLS)
    assert METROPOLE.pixel_m == _METROPOLE_CELL_M
    assert METROPOLE.top_m == _METROPOLE_TOP_M

    # Fixed H5rad `where` corner coordinates in metres (from the 2026-11-18 file header: 0 to 1,736,000 m).
    fixed_metropole_metres = {
        (53.67, -9.965): (0.0, 1_736_000.0),
        (52.54813781717718, 17.564202528305234): (1_736_000.0, 1_736_000.0),
        (38.14493289858148, -6.715173408021557): (0.0, 0.0),
        (37.45745953865351, 11.976054526221487): (1_736_000.0, 0.0),
    }
    for (lat, lon), (x_expected, y_expected) in fixed_metropole_metres.items():
        px, py = METROPOLE.project(lat, lon)
        assert abs(float(px) - x_expected) < 0.05, f"METROPOLE corner ({lat}, {lon}) X={float(px)} != {x_expected}"
        assert abs(float(py) - y_expected) < 0.05, f"METROPOLE corner ({lat}, {lon}) Y={float(py)} != {y_expected}"

    for lat, lon in ((45.0, 0.0), (48.57, 7.75)):
        px_ref, py_ref = _independent_metropole_xy(lat, lon)
        px_got, py_got = METROPOLE.project(lat, lon)
        assert abs(float(px_got) - px_ref) < 0.05
        assert abs(float(py_got) - py_ref) < 0.05

        # Single 1x1 cell painted using fixed literal 500.0 m and 1,736,000.0 m (no 3x3 tolerance cushion).
        col_ref = int(px_ref // _METROPOLE_CELL_M)
        row_ref = int((_METROPOLE_TOP_M - py_ref) // _METROPOLE_CELL_M)
        classes = np.zeros((_METROPOLE_ROWS, _METROPOLE_COLS), dtype=np.uint8)
        classes[row_ref, col_ref] = 9
        frame = RadarFrame(end=END, classes=classes, area=METROPOLE)
        c_lat, c_lon = _invert_project(
            METROPOLE,
            (col_ref + 0.5) * _METROPOLE_CELL_M,
            _METROPOLE_TOP_M - (row_ref + 0.5) * _METROPOLE_CELL_M,
            lat,
            lon,
        )
        out, inside = sample_classes(frame, 10, np.array([[c_lon]]), np.array([[c_lat]]))
        assert bool(inside[0, 0]) and int(out[0, 0]) == 9


def test_opera_fixed_metre_references_and_prime_meridian_without_shared_constants() -> None:
    """Compare OPERA LAEA projected metres and single-cell rendering against fixed literal metre references (never reusing
    OPERA_PIXEL_M or EUROPE.top_m) so +1000 m X shifts (W:70) and 9.99 deg meridian mutations (W:66) fail here."""
    assert (EUROPE.rows, EUROPE.cols) == (_OPERA_ROWS, _OPERA_COLS)
    assert EUROPE.pixel_m == _OPERA_CELL_M
    assert EUROPE.top_m == _OPERA_TOP_M

    # Fixed ODIM LAEA metre coordinates: projection origin (55 N, 10 E) -> (1,950,000 m, 4,400,000 - 2,100,000 = 2,300,000 m)
    # and the four corners of the 2026-11-30 composite file.
    fixed_opera_metres = {
        (55.0, 10.0): (1_950_000.0, 2_300_000.0),
        (31.7462153182675, -10.4345768386404): (0.0, 0.0),
        (67.0228327624372, -39.5357864125034): (0.0, 4_400_000.0),
        (67.6210371071631, 57.8119647501499): (3_800_000.0, 4_400_000.0),
        (31.987650276733, 29.421038635578): (3_800_000.0, 0.0),
    }
    for (lat, lon), (x_expected, y_expected) in fixed_opera_metres.items():
        px, py = EUROPE.project(lat, lon)
        assert abs(float(px) - x_expected) < 0.05, f"OPERA ({lat}, {lon}) X={float(px)} != {x_expected}"
        assert abs(float(py) - y_expected) < 0.05, f"OPERA ({lat}, {lon}) Y={float(py)} != {y_expected}"

    # Pure WGS84 rendering check at (55.0 N, 10.0 E) without calling project(): (1950.0, 2100.0) is the exact shared
    # corner of the 2x2 block [2099:2101, 1949:1951], so bilinear weights sum 100% inside class 9 -> class 9.
    # Shifting _OPERA_X0 by +1000 m (W:70) drops it to class 5; changing _LON0 to 9.99 deg (W:66, +640 m) drops it to class 7.
    classes = np.zeros((_OPERA_ROWS, _OPERA_COLS), dtype=np.uint8)
    classes[2099:2101, 1949:1951] = 9
    frame = RadarFrame(end=END, classes=classes, area=EUROPE)
    out, inside = sample_classes(frame, 10, np.array([[10.0]]), np.array([[55.0]]))
    assert bool(inside[0, 0]) and int(out[0, 0]) == 9
