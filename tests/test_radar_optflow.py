"""Offline tests for pure-NumPy dense optical flow and bidirectional 1-minute radar morphing."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from app.radar_grid import ANTILLES, NODATA, UNDETECT
from app.radar_nowcast import NowcastStore, acrr_to_mm_h, speed_and_origin
from app.radar_optflow import advect_field, dense_flow, interpolate_1min, morph_frames
from tests.test_radar_nowcast import MARTINIQUE, acrr, fill, showers

T0 = int(datetime(2026, 11, 28, 19, 15, tzinfo=UTC).timestamp())


def _gaussian_storm(h: int, w: int, cy: float, cx: float, sigma: float = 4.5, peak: float = 12.0) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (peak * np.exp(-0.5 * (((yy - cy) ** 2 + (xx - cx) ** 2) / sigma**2))).astype(np.float32)


def _csi(truth: np.ndarray, pred: np.ndarray, threshold: float = 0.5) -> float:
    yt = truth >= threshold
    yp = pred >= threshold
    hits = int((yt & yp).sum())
    denom = int((yt | yp).sum())
    return hits / denom if denom > 0 else 1.0


def test_dense_flow_estimates_translation_and_guards_invalid_inputs() -> None:
    f0 = _gaussian_storm(64, 64, 30.0, 24.0)
    f1 = _gaussian_storm(64, 64, 33.0, 30.0)  # +3 px down, +6 px right
    flow = dense_flow(np.log1p(f0), np.log1p(f1))
    assert flow is not None
    vy, vx = flow
    wet = f0 >= 1.0
    assert float(vy[wet].mean()) == pytest.approx(3.0, abs=0.7)
    assert float(vx[wet].mean()) == pytest.approx(6.0, abs=0.7)

    # Automatic fallback (None) on dry, mismatched, tiny, uniform, or non-finite inputs.
    dry = np.zeros((64, 64), dtype=np.float32)
    assert dense_flow(dry, np.log1p(f1)) is None
    assert dense_flow(np.log1p(f0), np.log1p(f1[:32, :32])) is None
    assert dense_flow(np.ones((6, 6), dtype=np.float32), np.ones((6, 6), dtype=np.float32)) is None
    bad = np.log1p(f0).copy()
    bad[0, 0] = np.nan
    assert dense_flow(bad, np.log1p(f1)) is None


def test_bidirectional_morph_beats_linear_fade_on_moving_cell() -> None:
    f_t0 = _gaussian_storm(80, 80, 40.0, 25.0, sigma=4.0, peak=15.0)
    f_t5 = _gaussian_storm(80, 80, 40.0, 33.0, sigma=4.0, peak=15.0)  # true midpoint at cx=33
    f_t10 = _gaussian_storm(80, 80, 40.0, 41.0, sigma=4.0, peak=15.0)

    morphed, method = morph_frames(f_t0, f_t10, 0.5)
    linear = 0.5 * (f_t0 + f_t10)

    assert method == "optflow_bidirectional"
    assert _csi(f_t5, morphed, 0.5) > _csi(f_t5, linear, 0.5)
    assert float(np.mean(np.abs(f_t5 - morphed))) < float(np.mean(np.abs(f_t5 - linear)))
    assert float(morphed.max()) > 0.75 * float(f_t5.max())


def test_morph_endpoints_and_dry_fallback() -> None:
    f0 = _gaussian_storm(64, 64, 28.0, 28.0)
    f1 = _gaussian_storm(64, 64, 28.0, 34.0)

    out0, m0 = morph_frames(f0, f1, 0.0)
    out1, m1 = morph_frames(f0, f1, 1.0)
    assert m0 == "endpoint" and m1 == "endpoint"
    np.testing.assert_allclose(out0, f0)
    np.testing.assert_allclose(out1, f1)

    # Dry scenes trigger automatic linear fallback without failing.
    sparse0 = np.zeros((64, 64), dtype=np.float32)
    sparse1 = np.zeros((64, 64), dtype=np.float32)
    sparse0[10, 10] = 2.0
    out_fb, m_fb = morph_frames(sparse0, sparse1, 0.4)
    assert m_fb == "linear_fallback"
    np.testing.assert_allclose(out_fb, 0.6 * sparse0)


def test_nodata_never_bleeds_into_advection_or_morph() -> None:
    raw = np.zeros((64, 64), dtype=np.uint16)
    raw[24:36, 20:32] = acrr(6.0)
    raw[:, 40:] = NODATA
    raw[10:15, 10:15] = UNDETECT

    mm_h, valid = acrr_to_mm_h(raw)
    assert float(mm_h.max()) == pytest.approx(6.0, abs=0.2)
    assert not bool(valid[:, 40:].any())
    assert bool(valid[10:15, 10:15].all())

    vy = np.zeros((64, 64), dtype=np.float32)
    vx = np.full((64, 64), 4.0, dtype=np.float32)
    adv = advect_field(mm_h, vy, vx, 1.0, valid_mask=valid)
    assert np.isfinite(adv).all()
    assert float(adv.max()) <= 6.1


def test_interpolate_1min_generates_four_steps_with_single_flow_pass() -> None:
    f0 = _gaussian_storm(64, 64, 32.0, 22.0)
    f1 = _gaussian_storm(64, 64, 32.0, 32.0)
    frames = interpolate_1min(f0, f1, steps=5)
    assert len(frames) == 4
    centers = [float(np.unravel_index(int(np.argmax(frame)), frame.shape)[1]) for frame, _ in frames]
    assert centers == sorted(centers)
    assert all(method == "optflow_bidirectional" for _, method in frames)
    assert interpolate_1min(f0, f1, steps=1) == []


def test_nowcast_store_interpolate_1min_and_dense_forecast_with_fft_fallback(tmp_path: Path) -> None:
    store = NowcastStore(tmp_path)
    fill(store, T0)

    # 1-minute interpolation between T0 - 300 and T0.
    interp = store.interpolate_1min(T0 - 300, T0, steps=5)
    assert interp is not None and len(interp) == 4
    assert [ts for ts, _, _ in interp] == [T0 - 240, T0 - 180, T0 - 120, T0 - 60]
    assert all(method == "optflow_bidirectional" for _, _, method in interp)
    assert store.interpolate_1min(T0, T0) is None
    assert store.interpolate_1min(T0 - 9999, T0) is None

    # Dense forecast captures the approaching shower and reports westward trade-wind motion.
    dense = store.forecast_dense(*MARTINIQUE, now=T0 + 60)
    fft = store.forecast(*MARTINIQUE, now=T0 + 60)
    assert dense is not None and fft is not None
    assert dense.state == "optflow_dense"
    assert fft.state == "measured"
    assert any(r is not None and r >= 1.0 for r in dense.rates_mm_h[1:4])
    speed, origin = speed_and_origin(dense.vec)
    assert speed > 10.0 and origin == pytest.approx(90.0, abs=25.0)

    # Automatic fallback to FFT reference when T0 - 300 is missing or island is dry / NODATA.
    store_gap = NowcastStore(tmp_path / "gap")
    store_gap.add(T0 - 900, showers(-15), now=T0 - 800)
    store_gap.add(T0, showers(0), now=T0 + 60)
    fb_gap = store_gap.forecast_dense(*MARTINIQUE, now=T0 + 60)
    assert fb_gap is not None and fb_gap.state == "measured"

    store_dry = NowcastStore(tmp_path / "dry")
    dry = np.zeros((ANTILLES.rows, ANTILLES.cols), dtype=np.uint16)
    store_dry.add(T0 - 300, dry, now=T0 - 200)
    store_dry.add(T0, dry, now=T0 + 60)
    fb_dry = store_dry.forecast_dense(*MARTINIQUE, now=T0 + 60)
    assert fb_dry is not None and fb_dry.state == "none" and fb_dry.rates_mm_h == [0.0] * 6



def test_dense_forecast_keeps_the_rigid_one_when_the_flows_disagree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A dense flow fits any two frames, even unrelated ones (it then moved rain ~15 px a step): without the rigid measure
    # behind it, the calibrated rigid forecast is served.
    import app.radar_nowcast as nowcast

    store = NowcastStore(tmp_path)
    fill(store, T0)
    rigid = store.forecast(*MARTINIQUE, now=T0 + 60)
    assert rigid is not None and rigid.state == "measured"
    agreeing = store.forecast_dense(*MARTINIQUE, now=T0 + 60)
    assert agreeing is not None and agreeing.state == "optflow_dense"

    def wild_flow(field0: np.ndarray, field1: np.ndarray, **_: object) -> tuple[np.ndarray, np.ndarray]:
        return np.full(field0.shape, 15.0, dtype=np.float32), np.full(field0.shape, -15.0, dtype=np.float32)

    monkeypatch.setattr(nowcast, "dense_flow", wild_flow)
    kept = store.forecast_dense(*MARTINIQUE, now=T0 + 60)
    assert kept is not None
    assert kept.state == "measured"
    assert kept.rates_mm_h == rigid.rates_mm_h
