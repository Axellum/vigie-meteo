"""Pluie apprise (`app/rain_model.py`) : mêmes entrées et mêmes probabilités qu'à l'apprentissage, et une ombre qui ne sert rien."""

from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import rain_model as rm
from app.config import Settings
from app.main import create_app, shadow_after_new_frame, watch_rain_model
from app.radar_grid import PIXEL_M, SIZE, TOP_M, RadarFrame, project
from app.radar_scale import codes_from_mm_h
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
    x, seen, change = computed
    assert np.array_equal(seen, reference["seen"])
    assert 0 < seen.sum() < len(seen)  # la scène a des points hors de la zone mesurée
    assert x.shape == (len(seen), 52)
    np.testing.assert_allclose(x[seen], reference["x"][seen], atol=2e-3)
    assert change.shape == (len(seen), rm.CHANGES) and change.dtype == np.float32
    np.testing.assert_allclose(change[seen], reference["change"][seen], atol=2e-3)
    assert (np.abs(change[seen]).max(axis=0) > 0.05).all()  # chaque nombre bouge dans la scène : l'ordre des colonnes est bien contrôlé
    np.testing.assert_allclose(change[:, 1], x[:, 42], atol=1e-5)  # au point et à 5,5 km, c'est la 43e entrée


def test_the_probabilities_are_those_of_the_training(reference, computed):
    x, seen, _ = computed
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
    x, seen, change = rm.features(lambda _m: dry, np.ones_like(dry, bool), scene.EPOCH, reference["row"], reference["col"])
    assert seen.all() and np.isfinite(x).all()
    assert not x[:, :46].any() and not change.any()
    assert rm.probabilities(x).max() < 0.05


def test_beyond_the_map_there_is_no_rain_to_change(monkeypatch):
    # Partout 1 mm/h puis 3 mm/h, et des averses qui vont vers l'est de 10 mailles en 5 min : l'amont du point le plus à l'ouest sort de la carte.
    flat = {0: 3.0, -5: 2.0, -10: 1.0, -15: 1.0}
    east = (np.zeros((rm.ROWS, rm.COLS), np.float32), np.full((rm.ROWS, rm.COLS), 10, np.float32))
    monkeypatch.setattr(rm, "motion", lambda *_: east)
    covered = np.ones((rm.ROWS, rm.COLS), bool)
    _, _, change = rm.features(lambda m: np.full(covered.shape, flat[m], np.float32), covered, scene.EPOCH, np.array([400, 400]), np.array([15, 400]))
    edge, inside = change.reshape(2, len(rm.CHANGE_STEPS), 3)
    np.testing.assert_allclose(inside, np.log(4 / 2), atol=1e-5)
    np.testing.assert_allclose(edge[0], np.log(4), atol=1e-5)  # dix minutes plus tôt, cette averse était hors de la carte : zéro, pas le bord répété
    assert not edge[1:].any()


# Quatre pluviomètres près des averses de la scène, posés à la main sur la grille : numéro, latitude, longitude, ligne, colonne.
GAUGES = (
    (37253001, 47.2650, 0.9932, 626, 699),  # vie-privee-ok : station publique
    (63089001, 45.8607, 3.2143, 486, 921),  # vie-privee-ok : station publique
    (8401001, 49.4238, 4.4925, 842, 1049),  # vie-privee-ok : station publique
    (50410003, 48.5857, -1.5052, 759, 449),  # vie-privee-ok : station publique
)


def _pixel(lat, lon):
    x, y = project(np.array([lat]), np.array([lon]))
    return int((TOP_M - y[0]) / PIXEL_M), int(x[0] / PIXEL_M)


@pytest.mark.parametrize(
    ("mm_h", "pixels_away", "rains"), [(0.12, 0, True), (0.06, 0, False), (0.6, 2, True), (0.6, 3, False), (0.3, 1, False)]
)
def test_the_rule_is_on_the_spot_or_strong_within_a_kilometre(mm_h, pixels_away, rains):
    lat, lon = 48.8217, 2.3378  # vie-privee-ok : Paris
    row, col = _pixel(lat, lon)
    for down, right in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        codes = np.zeros((SIZE, SIZE), np.uint8)
        codes[row + down * pixels_away, col + right * pixels_away] = codes_from_mm_h(np.array([mm_h], np.float32))[0]
        assert rm.radar_rule(codes, np.array([lat]), np.array([lon]))[0] == rains


@pytest.fixture
def shadow(tmp_path, frames):
    epochs = {scene.EPOCH + 60 * m: f for m, f in frames.items()}
    return rm.RainShadow(tmp_path / "rain-shadow", epochs.get, scene.covered, keep_days=30)


def test_the_shadow_writes_one_file_per_image(shadow, frames):
    assert shadow.run(scene.EPOCH) is True
    with np.load(shadow.directory / "2026-12-22" / f"{scene.EPOCH}.npz") as z:
        n = len(z["station"])
        assert z["chances"].shape == (n, 4) and z["chances"].dtype == np.uint8 and z["chances"].max() <= rm.PROBABILITY_SCALE
        assert z["rule"].shape == z["seen"].shape == (n,) and z["rule"].any() and not z["rule"].all()
        assert not z["seen"].all()  # des stations de la pointe bretonne sont hors de la zone mesurée
        station, chances, seen, rule = z["station"], z["chances"], z["seen"], z["rule"]
    assert shadow.run(scene.EPOCH) is False  # déjà calculée
    assert sorted(p.name for p in shadow.directory.rglob("*") if p.is_file()) == [f"{scene.EPOCH}.npz", rm.LATEST]


    # Ce qui est rangé pour un pluviomètre est bien le calcul fait à sa place : ni décalé, ni mal mis à l'échelle.
    numbers, lat, lon, row, col = (np.array(v) for v in zip(*GAUGES, strict=True))
    where = [int(np.flatnonzero(station == number)[0]) for number in numbers]
    covered = rm.covered_1km(scene.covered())
    x, _, _ = rm.features(lambda m: rm.rain_1km(frames[m].codes, covered), covered, scene.EPOCH, row, col)
    expected = rm.probabilities(x)
    assert np.ptp(expected[:, 0]) > 0.2
    assert seen[where].all()
    np.testing.assert_allclose(chances[where] / 200, expected, atol=0.0026)
    assert rule[where].tolist() == [bool(frames[0].codes[_pixel(a, o)]) for a, o in zip(lat, lon, strict=True)]


def test_the_inputs_of_the_last_image_are_kept_for_the_api(shadow, reference, computed):
    shadow.run(scene.EPOCH)
    with np.load(shadow.path(scene.EPOCH)) as day:
        chances = day["chances"]
    with np.load(shadow.directory / rm.LATEST, allow_pickle=False) as z:
        assert set(z.files) == {"epoch", "station", "lat", "lon", "inputs", "seen", "change"}  # aucune probabilité n'est servie
        assert int(z["epoch"]) == scene.EPOCH and not z["seen"].all()
        assert z["inputs"].shape == (len(z["station"]), 52) and z["inputs"].dtype == np.float32
        np.testing.assert_allclose(rm.probabilities(z["inputs"]), chances / rm.PROBABILITY_SCALE, atol=0.0026)
        i = int(np.flatnonzero(z["station"] == GAUGES[0][0])[0])
        assert abs(z["lat"][i] - GAUGES[0][1]) < 0.001 and abs(z["lon"][i] - GAUGES[0][2]) < 0.001
        # L'entrée n0 (la 34e) : la pluie du radar sur la maille du pluviomètre.
        covered = rm.covered_1km(scene.covered())
        assert z["inputs"][i, 33] == rm.rain_1km(scene.codes(0), covered)[GAUGES[0][3], GAUGES[0][4]] > 0
        # L'évolution est rangée sur la même ligne que les entrées du même pluviomètre.
        assert z["change"].shape == (len(z["station"]), rm.CHANGES)
        np.testing.assert_allclose(z["change"][:, 1], z["inputs"][:, 42], atol=1e-5)


def test_a_missing_image_writes_nothing(shadow):
    assert shadow.run(scene.EPOCH + 300) is False
    assert not shadow.directory.exists()


def test_the_purge_only_removes_old_days(shadow):
    for name in ("2026-11-20", "2026-11-22", "notes"):
        (shadow.directory / name).mkdir(parents=True)
    assert shadow.run(scene.EPOCH + 300) is False  # image absente : la purge passe quand même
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


def test_it_says_when_the_images_are_not_kept_long_enough(tmp_path, monkeypatch, caplog):
    radar = _Radar(tmp_path / "radar")
    radar.store.keep_seconds = 15 * 60
    monkeypatch.setenv("METEO_RAIN_MODEL_SHADOW", "1")
    monkeypatch.setenv("METEO_DB_PATH", str(tmp_path / "cache.db"))
    watch_rain_model(Settings(_env_file=None), _Later(), radar)
    assert "rien ne sera calculé" in caplog.text


def test_the_hook_accepts_a_radar_without_tiles(frames):
    later = _Later()
    partial(shadow_after_new_frame, None, later, None)(frames[0], 1)
    assert len(later.jobs) == 1


def test_the_setting_changes_nothing_to_the_api():
    off, on = (create_app(Settings(_env_file=None, METEO_DB_PATH=":memory:", METEO_RAIN_MODEL_SHADOW=v)).openapi() for v in (False, True))
    assert on == off


@pytest.mark.parametrize(("on", "written", "status"), [(True, True, 200), (True, False, 404), (False, True, 404)])
def test_the_api_reads_the_inputs_only_when_the_shadow_is_on(tmp_path, on, written, status):
    folder = tmp_path / "rain-shadow"
    folder.mkdir()
    if written:
        (folder / rm.LATEST).write_bytes(b"entrees")
    app = create_app(Settings(_env_file=None, METEO_DB_PATH=str(tmp_path / "cache.db"), METEO_RAIN_MODEL_SHADOW=on))
    app.state.settings = Settings(_env_file=None, METEO_DB_PATH=str(tmp_path / "cache.db"), METEO_RAIN_MODEL_SHADOW=on)
    answer = TestClient(app).get("/v1/rain-model/inputs")
    assert answer.status_code == status
    assert (answer.content == b"entrees") == (status == 200)
    if status == 200:
        assert answer.headers["cache-control"] == "no-store"


def test_a_write_that_fails_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    target = tmp_path / rm.LATEST
    rm._write(target, epoch=1)

    def cut(handle, **_):
        handle.write(b"un morceau")
        raise OSError("disque plein")

    monkeypatch.setattr(rm.np, "savez_compressed", cut)
    with pytest.raises(OSError, match="disque plein"):
        rm._write(target, epoch=2)
    assert [p.name for p in tmp_path.iterdir()] == [rm.LATEST]
    with np.load(target) as z:
        assert int(z["epoch"]) == 1
