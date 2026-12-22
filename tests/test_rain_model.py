"""Pluie apprise (`app/rain_model.py`) : mêmes entrées et mêmes probabilités qu'à l'apprentissage, et une ombre qui ne sert rien."""

from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from app import rain_model as rm
from app.config import Settings
from app.main import create_app, shadow_after_new_frame, watch_rain_model
from app.radar_grid import RadarFrame
from tests import rain_scene as scene

# Calculé par le code de l'apprentissage (SciPy et scikit-learn, absents d'ici) sur la même scène inventée.
REFERENCE = Path(__file__).parent / "fixtures" / "rain_model_reference.npz"


@pytest.fixture(scope="module")
def reference():
    with np.load(REFERENCE) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def frames():
    return {m: RadarFrame(end=datetime.fromtimestamp(scene.EPOCH + 60 * m, tz=UTC), codes=scene.codes(m)) for m in (0, -5, -10, -15)}


@pytest.fixture(scope="module")
def computed(reference, frames):
    covered = rm.covered_1km(scene.covered())
    return rm.features(lambda m: rm.rain_1km(frames[m].codes, covered), covered, scene.EPOCH, reference["row"], reference["col"])


def test_the_inputs_are_those_of_the_training(reference, computed):
    x, seen = computed
    assert np.array_equal(seen, reference["seen"])
    assert 0 < seen.sum() < len(seen)  # la scène a des points hors de la zone mesurée
    assert x.shape == (len(seen), 52)
    np.testing.assert_allclose(x[seen], reference["x"][seen], atol=2e-3)


def test_the_probabilities_are_those_of_the_training(reference, computed):
    x, seen = computed
    expected = reference["probabilities"][seen]
    assert expected.max() > 0.8 and expected.min() < 0.05  # du sec et du mouillé
    np.testing.assert_allclose(rm.probabilities(reference["x"][seen]), expected, atol=1e-6)
    np.testing.assert_allclose(rm.probabilities(x[seen]), expected, atol=0.01)


def test_the_gaussian_keeps_a_constant_field_and_the_highest_reads_its_rectangle():
    assert np.allclose(rm.gaussian(np.full((40, 30), 3.0, np.float32), (2.0, 5.0)), 3.0)
    field = np.zeros((60, 60), np.float32)
    field[30, 30] = 1
    rows, cols = np.nonzero(rm.highest_around(field, 5.0))
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (26, 34, 24, 36)


def test_a_dry_country_has_no_motion_and_low_chances(reference):
    dry = np.zeros((rm.ROWS, rm.COLS), np.float32)
    x, seen = rm.features(lambda _m: dry, np.ones_like(dry, bool), scene.EPOCH, reference["row"], reference["col"])
    assert seen.all() and np.isfinite(x).all()
    assert not x[:, :46].any()
    assert rm.probabilities(x).max() < 0.05


@pytest.fixture
def shadow(tmp_path, frames):
    epochs = {scene.EPOCH + 60 * m: f for m, f in frames.items()}
    return rm.RainShadow(tmp_path / "rain-shadow", epochs.get, scene.covered, keep_days=30)


def test_the_shadow_writes_one_file_per_image(shadow):
    assert shadow.run(scene.EPOCH) is True
    with np.load(shadow.directory / "2026-12-22" / f"{scene.EPOCH}.npz") as z:
        n = len(z["station"])
        assert z["chances"].shape == (n, 4) and z["chances"].dtype == np.uint8 and z["chances"].max() <= rm.PROBABILITY_SCALE
        assert z["rule"].shape == z["seen"].shape == (n,) and z["rule"].any() and not z["rule"].all()
    assert shadow.run(scene.EPOCH) is False  # déjà calculée
    assert [p.suffix for p in shadow.directory.rglob("*") if p.is_file()] == [".npz"]


def test_a_missing_image_writes_nothing(shadow):
    assert shadow.run(scene.EPOCH + 300) is False
    assert not shadow.directory.exists()


def test_the_purge_only_removes_old_days(shadow):
    for name in ("2026-11-20", "2026-11-22", "notes"):
        (shadow.directory / name).mkdir(parents=True)
    shadow.purge(scene.EPOCH)
    assert sorted(p.name for p in shadow.directory.iterdir()) == ["2026-11-22", "notes"]


class _Later:
    def __init__(self):
        self.jobs = []

    def submit(self, name, job):
        self.jobs.append((name, job))


class _Radar:
    def __init__(self, directory):
        self.store = type("Store", (), {"directory": directory, "keep_seconds": 10800})()
        self.on_new_frame = None


def test_it_is_off_unless_asked(tmp_path):
    radar = _Radar(tmp_path)
    assert watch_rain_model(Settings(_env_file=None), _Later(), radar) is None
    assert radar.on_new_frame is None


def test_it_runs_after_the_tiles_when_asked(tmp_path, frames, monkeypatch):
    seen, later, radar = [], _Later(), _Radar(tmp_path / "radar")
    radar.on_new_frame = lambda frame, stamp: seen.append(("tiles", frame.epoch, stamp))
    monkeypatch.setenv("METEO_RAIN_MODEL_SHADOW", "1")
    monkeypatch.setenv("METEO_DB_PATH", str(tmp_path / "cache.db"))
    shadow = watch_rain_model(Settings(_env_file=None), later, radar)
    assert shadow is not None and shadow.directory == (tmp_path / "rain-shadow").resolve()
    monkeypatch.setattr(shadow, "run", lambda epoch: seen.append(("rain", epoch)))
    radar.on_new_frame(frames[0], 7)
    assert seen == [("tiles", scene.EPOCH, 7)]  # le calcul attend son tour, dans le fil lent
    [(name, job)] = later.jobs
    job()
    assert name == "pluie apprise" and seen[-1] == ("rain", scene.EPOCH)


def test_the_hook_accepts_a_radar_without_tiles(frames):
    later = _Later()
    partial(shadow_after_new_frame, None, later, None)(frames[0], 1)
    assert len(later.jobs) == 1


def test_no_route_serves_it():
    paths = create_app(Settings(_env_file=None, METEO_DB_PATH=":memory:")).openapi()["paths"]
    assert not [p for p in paths if "chance" in p or "shadow" in p or "ombre" in p]
