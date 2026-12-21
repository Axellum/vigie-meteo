"""Pure-NumPy dense pyramidal optical flow and bidirectional 1-minute radar morphing.

Implements Chantier 3 radar temporal interpolation and non-rigid advection without external
CV or deep-learning runtime dependencies (NumPy only), with automatic fallback to linear
blending or rigid translation whenever wet coverage is sparse, inputs are invalid, or
displacement diverges.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

DEFAULT_LEVELS = 4
DEFAULT_WIN_SIGMA = 4.5
DEFAULT_SMOOTH_SIGMA = 2.5
DEFAULT_ITERS = 3
DEFAULT_MAX_DISP = 20.0
DEFAULT_MIN_WET = 0.003
DEFAULT_WET_MM_H = 0.5
MAX_RAIN_MM_H = 150.0

MorphMethod = Literal["endpoint", "optflow_bidirectional", "linear_fallback"]


def _gauss_kernel_1d(sigma: float, radius: int | None = None) -> np.ndarray:
    """Normalized 1D Gaussian kernel in float32."""
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float32)
    r = max(1, int(round(2.5 * sigma))) if radius is None else max(0, radius)
    x = np.arange(-r, r + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return (kernel / kernel.sum()).astype(np.float32)


def _blur2d(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Separable 2D convolution with edge replication padding."""
    radius = len(kernel) // 2
    if radius == 0:
        return arr.astype(np.float32, copy=False)
    h, w = arr.shape
    padded_x = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.zeros((h, w), dtype=np.float32)
    for idx, weight in enumerate(kernel):
        tmp += float(weight) * padded_x[:, idx : idx + w]
    padded_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros((h, w), dtype=np.float32)
    for idx, weight in enumerate(kernel):
        out += float(weight) * padded_y[idx : idx + h, :]
    return out


def _bilinear_sample(arr: np.ndarray, map_y: np.ndarray, map_x: np.ndarray) -> np.ndarray:
    """Bilinear lookup on a 2D array with border clamping."""
    h, w = arr.shape
    x = np.clip(map_x, 0.0, max(0.0, float(w - 1) - 1e-4))
    y = np.clip(map_y, 0.0, max(0.0, float(h - 1) - 1e-4))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (x - x0).astype(np.float32)
    wy = (y - y0).astype(np.float32)
    return (
        (1.0 - wy) * ((1.0 - wx) * arr[y0, x0] + wx * arr[y0, x1])
        + wy * ((1.0 - wx) * arr[y1, x0] + wx * arr[y1, x1])
    ).astype(np.float32)


def _downsample2x(arr: np.ndarray) -> np.ndarray:
    """2x2 block average downsampling."""
    h, w = arr.shape
    h2, w2 = h // 2, w // 2
    return arr[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2).mean(axis=(1, 3)).astype(np.float32)


def _upsample_flow(flow: np.ndarray, target_hw: tuple[int, int], axis_scale: float) -> np.ndarray:
    """Upsample one flow component to `target_hw` and scale displacement accordingly."""
    th, tw = target_hw
    sh, sw = flow.shape
    yy = (np.arange(th, dtype=np.float32) + 0.5) * (sh / th) - 0.5
    xx = (np.arange(tw, dtype=np.float32) + 0.5) * (sw / tw) - 0.5
    gy, gx = np.meshgrid(yy, xx, indexing="ij")
    return (_bilinear_sample(flow, gy, gx) * axis_scale).astype(np.float32)


def dense_flow(
    field0: np.ndarray,
    field1: np.ndarray,
    *,
    levels: int = DEFAULT_LEVELS,
    win_sigma: float = DEFAULT_WIN_SIGMA,
    smooth_sigma: float = DEFAULT_SMOOTH_SIGMA,
    iters: int = DEFAULT_ITERS,
    max_disp: float = DEFAULT_MAX_DISP,
    min_wet: float = DEFAULT_MIN_WET,
    wet_threshold: float = math.log1p(DEFAULT_WET_MM_H),
) -> tuple[np.ndarray, np.ndarray] | None:
    """Estimate dense displacement `(vy, vx)` in pixels from `field0` to `field1` via pyramidal Lucas-Kanade.

    Expects log-intensity fields (for example `np.log1p(rain_mm_h)`). Returns `None` if shapes differ,
    the grid is too small, non-finite values are present, or wet coverage is below `min_wet`.
    """
    if field0.ndim != 2 or field0.shape != field1.shape or min(field0.shape) < 8:
        return None
    f0 = np.asarray(field0, dtype=np.float32)
    f1 = np.asarray(field1, dtype=np.float32)
    if not (np.isfinite(f0).all() and np.isfinite(f1).all()):
        return None
    wet = min(float((f0 >= wet_threshold).mean()), float((f1 >= wet_threshold).mean()))
    if wet < min_wet:
        return None
    if float(f0.max() - f0.min()) < 1e-4 or float(f1.max() - f1.min()) < 1e-4:
        return None

    k_pre = _gauss_kernel_1d(1.0, 2)
    pyr0 = [_blur2d(f0, k_pre)]
    pyr1 = [_blur2d(f1, k_pre)]
    for _ in range(1, max(1, levels)):
        if min(pyr0[-1].shape) < 16:
            break
        pyr0.append(_downsample2x(pyr0[-1]))
        pyr1.append(_downsample2x(pyr1[-1]))

    k_win = _gauss_kernel_1d(win_sigma)
    k_smooth = _gauss_kernel_1d(smooth_sigma)
    vy = np.zeros_like(pyr0[-1], dtype=np.float32)
    vx = np.zeros_like(pyr0[-1], dtype=np.float32)

    for lvl in range(len(pyr0) - 1, -1, -1):
        a = pyr0[lvl]
        b = pyr1[lvl]
        h, w = a.shape
        if lvl < len(pyr0) - 1:
            ph, pw = vy.shape
            vy = _upsample_flow(vy, (h, w), h / ph)
            vx = _upsample_flow(vx, (h, w), w / pw)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for _ in range(iters):
            bw = _bilinear_sample(b, yy + vy, xx + vx)
            it = bw - a
            ix = np.zeros_like(a)
            iy = np.zeros_like(a)
            ix[:, 1:-1] = 0.25 * (a[:, 2:] - a[:, :-2] + bw[:, 2:] - bw[:, :-2])
            iy[1:-1, :] = 0.25 * (a[2:, :] - a[:-2, :] + bw[2:, :] - bw[:-2, :])
            ixx = _blur2d(ix * ix, k_win)
            iyy = _blur2d(iy * iy, k_win)
            ixy = _blur2d(ix * iy, k_win)
            ixt = _blur2d(ix * it, k_win)
            iyt = _blur2d(iy * it, k_win)

            reg = np.float32(1e-2)
            a11 = ixx + reg
            a22 = iyy + reg
            det = a11 * a22 - ixy * ixy
            valid = det > 1e-5
            safe_det = np.maximum(det, 1e-5)
            du = np.where(valid, (-a22 * ixt + ixy * iyt) / safe_det, 0.0)
            dv = np.where(valid, (ixy * ixt - a11 * iyt) / safe_det, 0.0)
            step_lim = 2.5
            vx = np.clip(vx + np.clip(du, -step_lim, step_lim), -max_disp, max_disp)
            vy = np.clip(vy + np.clip(dv, -step_lim, step_lim), -max_disp, max_disp)
        vx = _blur2d(vx, k_smooth)
        vy = _blur2d(vy, k_smooth)

    vy = np.clip(vy, -max_disp, max_disp).astype(np.float32)
    vx = np.clip(vx, -max_disp, max_disp).astype(np.float32)
    if not (np.isfinite(vy).all() and np.isfinite(vx).all()):
        return None
    return vy, vx


def advect_field(
    field: np.ndarray,
    vy: np.ndarray,
    vx: np.ndarray,
    scale: float,
    *,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Semi-Lagrangian backward warp of `field` along `(vy, vx) * scale`.

    When `valid_mask` is provided, invalid pixels (e.g. radar `NODATA`) are excluded from
    the bilinear support so missing-coverage sentinel values never bleed into wet areas.
    """
    h, w = field.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_y = yy - vy * np.float32(scale)
    map_x = xx - vx * np.float32(scale)
    clean = np.maximum(np.asarray(field, dtype=np.float32), 0.0)
    if valid_mask is None:
        return _bilinear_sample(clean, map_y, map_x)
    mask_f = valid_mask.astype(np.float32)
    num = _bilinear_sample(clean * mask_f, map_y, map_x)
    den = _bilinear_sample(mask_f, map_y, map_x)
    return np.where(den >= 0.5, num / np.maximum(den, 0.5), 0.0).astype(np.float32)


def _prepare_morph_pair(
    frame0_mm_h: np.ndarray,
    frame1_mm_h: np.ndarray,
    valid0: np.ndarray | None,
    valid1: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    f0 = np.nan_to_num(np.asarray(frame0_mm_h, dtype=np.float32), nan=0.0, posinf=MAX_RAIN_MM_H, neginf=0.0)
    f1 = np.nan_to_num(np.asarray(frame1_mm_h, dtype=np.float32), nan=0.0, posinf=MAX_RAIN_MM_H, neginf=0.0)
    f0 = np.clip(f0, 0.0, MAX_RAIN_MM_H)
    f1 = np.clip(f1, 0.0, MAX_RAIN_MM_H)
    if valid0 is not None:
        f0 = np.where(valid0, f0, 0.0)
    if valid1 is not None:
        f1 = np.where(valid1, f1, 0.0)
    return f0, f1, valid0, valid1


def _morph_with_flows(
    f0: np.ndarray,
    f1: np.ndarray,
    alpha: float,
    fwd: tuple[np.ndarray, np.ndarray] | None,
    bwd: tuple[np.ndarray, np.ndarray] | None,
    valid0: np.ndarray | None,
    valid1: np.ndarray | None,
) -> tuple[np.ndarray, MorphMethod]:
    if alpha <= 0.0:
        return f0.copy(), "endpoint"
    if alpha >= 1.0:
        return f1.copy(), "endpoint"
    if fwd is None or bwd is None:
        blended = np.clip((1.0 - alpha) * f0 + alpha * f1, 0.0, MAX_RAIN_MM_H).astype(np.float32)
        return blended, "linear_fallback"
    w0 = advect_field(f0, fwd[0], fwd[1], alpha, valid_mask=valid0)
    w1 = advect_field(f1, bwd[0], bwd[1], 1.0 - alpha, valid_mask=valid1)
    morphed = np.clip((1.0 - alpha) * w0 + alpha * w1, 0.0, MAX_RAIN_MM_H).astype(np.float32)
    return morphed, "optflow_bidirectional"


def morph_frames(
    frame0_mm_h: np.ndarray,
    frame1_mm_h: np.ndarray,
    alpha: float,
    *,
    max_disp: float = DEFAULT_MAX_DISP,
    min_wet: float = DEFAULT_MIN_WET,
    wet_mm_h: float = DEFAULT_WET_MM_H,
    valid0: np.ndarray | None = None,
    valid1: np.ndarray | None = None,
) -> tuple[np.ndarray, MorphMethod]:
    """Interpolate a frame at phase `alpha` in `[0, 1]` via bidirectional optical-flow morphing.

    Falls back automatically to linear blending when either flow cannot be reliably estimated.
    """
    f0, f1, v0, v1 = _prepare_morph_pair(frame0_mm_h, frame1_mm_h, valid0, valid1)
    if alpha <= 0.0:
        return f0.copy(), "endpoint"
    if alpha >= 1.0:
        return f1.copy(), "endpoint"
    if f0.shape != f1.shape:
        raise ValueError(f"shape mismatch: {f0.shape} vs {f1.shape}")

    log0 = np.log1p(f0)
    log1 = np.log1p(f1)
    wet_thr = math.log1p(wet_mm_h)
    fwd = dense_flow(log0, log1, max_disp=max_disp, min_wet=min_wet, wet_threshold=wet_thr)
    bwd = dense_flow(log1, log0, max_disp=max_disp, min_wet=min_wet, wet_threshold=wet_thr) if fwd is not None else None
    return _morph_with_flows(f0, f1, alpha, fwd, bwd, v0, v1)


def interpolate_1min(
    frame0_mm_h: np.ndarray,
    frame1_mm_h: np.ndarray,
    *,
    steps: int = 5,
    max_disp: float = DEFAULT_MAX_DISP,
    min_wet: float = DEFAULT_MIN_WET,
    wet_mm_h: float = DEFAULT_WET_MM_H,
    valid0: np.ndarray | None = None,
    valid1: np.ndarray | None = None,
) -> list[tuple[np.ndarray, MorphMethod]]:
    """Generate `steps - 1` intermediate frames (`1..steps-1`) between two consecutive radar frames.

    Estimates forward and backward dense optical flow once per frame pair. Returns an empty list
    if `steps <= 1`.
    """
    if steps <= 1:
        return []
    f0, f1, v0, v1 = _prepare_morph_pair(frame0_mm_h, frame1_mm_h, valid0, valid1)
    if f0.shape != f1.shape:
        raise ValueError(f"shape mismatch: {f0.shape} vs {f1.shape}")

    log0 = np.log1p(f0)
    log1 = np.log1p(f1)
    wet_thr = math.log1p(wet_mm_h)
    fwd = dense_flow(log0, log1, max_disp=max_disp, min_wet=min_wet, wet_threshold=wet_thr)
    bwd = dense_flow(log1, log0, max_disp=max_disp, min_wet=min_wet, wet_threshold=wet_thr) if fwd is not None else None

    return [_morph_with_flows(f0, f1, k / float(steps), fwd, bwd, v0, v1) for k in range(1, steps)]
