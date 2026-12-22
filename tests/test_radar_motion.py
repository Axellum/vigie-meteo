"""Images calculées entre deux images radar (`app/radar_motion.py`) et leurs routes."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.radar_grid import TRANSPARENT_TILE, Points, RadarFrame, SmoothSample, sample_both, tile_png
from app.radar_merge import COVERAGE_FILE, save_covered
from app.radar_motion import MAX_GAP_S, MotionField, MotionStore, computed_epochs, computed_tile_png
from app.radar_world import EUROPE, project_opera
from tests.test_radar import EPOCH, read_png
from tests.test_radar_merge import api_client, france_frame, tile_of, western_coverage

END = datetime.fromtimestamp(EPOCH, tz=UTC)
CENTRE = (50.0, 12.0)
STEP = 300
Z = 6


def shower(east_km: float = 0.0, minutes: int = 0, at: tuple[float, float] = CENTRE) -> RadarFrame:
    """Une image d'OPERA avec une averse lisse de ~100 km, à `east_km` à l'est du point."""
    x, y = project_opera(*at)
    col, row = x / EUROPE.pixel_m + east_km, (EUROPE.top_m - y) / EUROPE.pixel_m
    rr, cc = np.ogrid[: EUROPE.rows, : EUROPE.cols]
    classes = np.rint(8.0 * np.exp(-((rr - row) ** 2 + (cc - col) ** 2) / (2 * 35.0**2))).astype(np.uint8)
    return RadarFrame(end=END + timedelta(minutes=minutes), classes=classes, area=EUROPE)


def dry(minutes: int = 0) -> RadarFrame:
    return RadarFrame(end=END + timedelta(minutes=minutes), classes=np.zeros((EUROPE.rows, EUROPE.cols), np.uint8), area=EUROPE)


@pytest.fixture(scope="module")
def pair() -> tuple[RadarFrame, RadarFrame, MotionField]:
    first, last = shower(0), shower(12, 5)
    return first, last, MotionField.between(first, last)


def reader(frame: RadarFrame, z: int = Z) -> Callable[[Points], SmoothSample]:
    return lambda points: sample_both(frame, z, points)[1]


def pixels(motion: MotionField, first: RadarFrame, last: RadarFrame, alpha: float, style: str = "classes") -> np.ndarray:
    x, y, _, _ = tile_of(*CENTRE, Z)
    png = computed_tile_png(motion, reader(first), reader(last), alpha, Z, x, y, style)  # type: ignore[arg-type]
    return read_png(png)


def test_one_image_a_minute_between_two_measured_ones() -> None:
    assert computed_epochs(0, 300) == [60, 120, 180, 240]
    assert computed_epochs(0, 360) == [60, 120, 180, 240, 300]
    assert computed_epochs(0, 60) == [] and computed_epochs(300, 300) == [] and computed_epochs(300, 0) == []
    assert computed_epochs(0, MAX_GAP_S) != [] and computed_epochs(0, MAX_GAP_S + 60) == []


def test_the_motion_of_a_shower_is_found_in_metres_and_in_degrees(pair: tuple[RadarFrame, RadarFrame, MotionField]) -> None:
    _, _, motion = pair
    assert motion.forward is not None and motion.backward is not None
    x, y = project_opera(*CENTRE)
    row, col = int((EUROPE.top_m - y) / motion.cell_m), int(x / motion.cell_m)
    assert motion.forward[1, row, col] == pytest.approx(12_000, rel=0.15)
    assert abs(motion.forward[0, row, col]) < 1500
    assert motion.backward[1, row, col] == pytest.approx(-12_000, rel=0.15)
    shifts = motion.shifts(np.array([[CENTRE[1]]]), np.array([[CENTRE[0]]]))
    assert shifts is not None
    (east, north), _ = shifts
    moved = project_opera(CENTRE[0] + north[0, 0], CENTRE[1] + east[0, 0])
    assert moved[0] - x == pytest.approx(motion.forward[1, row, col], rel=0.1) and abs(moved[1] - y) < 1500


def test_the_shower_moves_instead_of_fading(pair: tuple[RadarFrame, RadarFrame, MotionField]) -> None:
    first, last, motion = pair
    truth = shower(6)
    x, y, _, _ = tile_of(*CENTRE, Z)
    seen = read_png(tile_png(truth, Z, x, y))
    moved = pixels(motion, first, last, 0.5)
    faded = pixels(MotionField(EUROPE, motion.cell_m, None, None), first, last, 0.5)
    assert (moved != seen).mean() < 0.5 * (faded != seen).mean()


def test_near_a_measured_image_the_computed_one_is_that_image(pair: tuple[RadarFrame, RadarFrame, MotionField]) -> None:
    first, last, motion = pair
    x, y, _, _ = tile_of(*CENTRE, Z)
    for alpha, frame in ((1e-6, first), (1 - 1e-6, last)):
        for style in ("classes", "smooth"):
            measured = read_png(tile_png(frame, Z, x, y, style))  # type: ignore[arg-type]
            assert (pixels(motion, first, last, alpha, style) != measured).mean() < 0.02


def test_no_rain_is_made_up() -> None:
    motion = MotionField.between(dry(), dry(5))
    assert motion.forward is None
    x, y, _, _ = tile_of(*CENTRE, Z)
    assert computed_tile_png(motion, reader(dry()), reader(dry()), 0.5, Z, x, y, "smooth") == TRANSPARENT_TILE


def test_the_motion_is_searched_once_and_shared_by_file(tmp_path: Path, pair: tuple[RadarFrame, RadarFrame, MotionField]) -> None:
    first, last, motion = pair
    calls: list[int] = []

    def load() -> tuple[RadarFrame, RadarFrame]:
        calls.append(1)
        return first, last

    path = tmp_path / "a" / "motion.npz"
    store = MotionStore()
    found = store.fetch(("k",), path, EUROPE, load)
    assert store.fetch(("k",), path, EUROPE, load) is found and len(calls) == 1
    other = MotionStore().fetch(("k",), path, EUROPE, load)  # l'autre processus
    assert len(calls) == 1 and other is not None and other.forward is not None and motion.forward is not None
    assert np.abs(other.forward - motion.forward).max() < 10
    path.write_bytes(b"abime")
    assert MotionStore().fetch(("k",), path, EUROPE, load) is not None and len(calls) == 2
    assert MotionStore().fetch(("z",), None, EUROPE, lambda: None) is None


def address(client: TestClient, start: int, end: int, epoch: int, area: str = "europe") -> str:
    path = client.get(f"/v1/radar/{area}/frames").json()["computed"]["tile_path"]
    x, y, _, _ = tile_of(*CENTRE, Z)
    return path.format(start=start, end=end, epoch=epoch, z=Z, x=x, y=y)


def test_the_route_serves_computed_tiles_apart_from_the_measured_ones(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        radars = client.app.state.radars
        radars["europe"].store.save(shower(0))
        radars["europe"].store.save(shower(12, 5))
        for minutes in (0, 5):
            radars["france"].store.save(france_frame(end=END + timedelta(minutes=minutes)))
        save_covered(Path(radars["france"].store.directory) / COVERAGE_FILE, western_coverage())
        body = client.get("/v1/radar/europe/frames").json()
        assert [f["epoch"] for f in body["frames"]] == [EPOCH, EPOCH + STEP]  # les mesurées seulement
        assert body["computed"]["step_seconds"] == 60
        url = address(client, EPOCH, EPOCH + STEP, EPOCH + 120)
        r = client.get(url, params={"style": "smooth"})
        assert r.status_code == 200 and r.headers["x-radar-computed"] == "1" and "immutable" in r.headers["cache-control"]
        assert read_png(r.content).any()
        assert client.get(url, params={"style": "smooth"}).content == r.content
        assert client.get(url).content != r.content
        # gardée dans le dossier de la seconde image : elle partira avec elle
        assert len(list(Path(client.app.state.tiles.root).glob(f"radar/europe/{EPOCH + STEP}-*/computed/{EPOCH}-*/motion.npz"))) == 1
        for bad in ((EPOCH, EPOCH + STEP, EPOCH), (EPOCH, EPOCH + STEP, EPOCH + 90), (EPOCH - STEP, EPOCH, EPOCH - 60)):
            assert client.get(address(client, *bad)).status_code == 404


def test_only_two_images_that_follow_each_other(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        store = client.app.state.radars["north-america"].store
        from app.radar_world import NORTH_AMERICA

        for k in range(3):
            store.save(
                RadarFrame(
                    end=END + timedelta(minutes=5 * k), classes=np.zeros((NORTH_AMERICA.rows, NORTH_AMERICA.cols), np.uint8), area=NORTH_AMERICA
                )
            )
        assert client.get(address(client, EPOCH, EPOCH + STEP, EPOCH + 60, "north-america")).content == TRANSPARENT_TILE
        assert client.get(address(client, EPOCH, EPOCH + 2 * STEP, EPOCH + 60, "north-america")).status_code == 404


def test_computed_images_can_be_switched_off(tmp_path: Path) -> None:
    with api_client(tmp_path, METEO_RADAR_COMPUTED="0") as client:
        client.app.state.radars["europe"].store.save(shower(0))
        client.app.state.radars["europe"].store.save(shower(12, 5))
        for minutes in (0, 5):
            client.app.state.radars["france"].store.save(france_frame(end=END + timedelta(minutes=minutes)))
        assert client.get("/v1/radar/europe/frames").json()["computed"] is None
        assert client.get(f"/v1/radar/europe/computed/{EPOCH}/{EPOCH + STEP}/{EPOCH + 60}/6/33/21.png").status_code == 404


def test_the_motion_is_prepared_when_an_image_comes(tmp_path: Path) -> None:
    from app.main import after_new_frame

    with api_client(tmp_path) as client:
        state = client.app.state
        store = state.radars["reunion"].store
        area = store.area
        classes = np.zeros((area.rows, area.cols), np.uint8)
        classes[900:1100, 900:1100] = 5
        seen: list[int] = []
        for k in range(2):
            frame = RadarFrame(end=END + timedelta(minutes=5 * k), classes=np.roll(classes, 8 * k, axis=1), area=area)
            store.save(frame)
            after_new_frame(lambda f, _s: seen.append(f.epoch), state.prerenderer, state.radar_motions, [state.radar_views["reunion"]], None, frame, 1)
        state.prerenderer.wait()
        assert seen == [EPOCH, EPOCH + STEP]
        assert len(list(Path(state.tiles.root).glob("radar/reunion/*/computed/*/motion.npz"))) == 1
