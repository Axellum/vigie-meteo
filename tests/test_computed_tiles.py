"""La file des tuiles calculées (`app/computed_tiles.py`) et ce qui borne leur coût : une lecture par paire, un mouvement à la fois."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from app.computed_tiles import PairQueue, TooLate
from app.radar_grid import MIN_ZOOM, TRANSPARENT_TILE, Points, RadarFrame, _tile_lonlat_1d
from app.radar_merge import COVERAGE_FILE, save_covered
from app.radar_motion import MotionField, MotionStore, _NodePoints, _nodes, computed_tile_png
from app.radar_world import EUROPE, NORTH_AMERICA
from tests.test_radar import EPOCH
from tests.test_radar_merge import api_client, france_frame, tile_of, western_coverage
from tests.test_radar_motion import CENTRE, STEP, address, reader, shower


class Held:
    """Un premier travail qui occupe le fil jusqu'à `go`, pour que les suivants s'empilent."""

    def __init__(self, queue: PairQueue) -> None:
        self.go = threading.Event()
        started = threading.Event()

        def wait(_: object) -> bytes:
            started.set()
            self.go.wait(5)
            return b"premier"

        self.first = queue.submit("occupe", lambda: 1, wait)
        assert started.wait(5)


def test_the_tiles_of_a_pair_are_drawn_together_and_its_images_read_once() -> None:
    queue = PairQueue()
    held = Held(queue)
    done: list[str] = []

    def load(pair: str) -> str:
        done.append(f"lit {pair}")
        return pair

    def tile(name: str, pair: str) -> bytes:
        done.append(name + pair)
        return (name + pair).encode()

    asked = [(name, pair) for name in "123" for pair in "ab"]  # une animation : les paires sont mêlées
    waiting = [queue.submit(pair, lambda p=pair: load(p), lambda got, n=name: tile(n, got)) for name, pair in asked]
    held.go.set()
    assert [f.result(5) for f in waiting] == [(name + pair).encode() for name, pair in asked]
    assert done == ["lit a", "1a", "2a", "3a", "lit b", "1b", "2b", "3b"]
    # une tuile de la même paire, demandée ensuite : la paire est relue
    assert queue.submit("a", lambda: load("a"), lambda got: tile("4", got)).result(5) == b"4a" and done[-2:] == ["lit a", "4a"]
    queue.close()


def test_a_tile_that_waited_too_long_is_not_drawn() -> None:
    now = [0.0]
    queue = PairQueue(max_wait_s=8.0, clock=lambda: now[0])
    held = Held(queue)
    read: list[str] = []
    old = queue.submit("a", lambda: read.append("a") or 1, lambda _: b"a")
    now[0] = 5.0
    recent = queue.submit("b", lambda: read.append("b") or 1, lambda _: b"b")
    now[0] = 9.0
    held.go.set()
    with pytest.raises(TooLate):
        old.result(5)
    assert recent.result(5) == b"b" and read == ["b"]  # les images de la paire abandonnée ne sont pas lues

    def slow() -> int:
        now[0] += 20.0
        return 1

    with pytest.raises(TooLate):
        queue.submit("c", slow, lambda _: b"c").result(5)
    queue.close()


def test_a_failure_does_not_stop_the_queue() -> None:
    queue = PairQueue()
    held = Held(queue)

    def broken(_: object) -> bytes:
        raise ValueError("dessin")

    failed, drawn = queue.submit("a", lambda: 1, broken), queue.submit("a", lambda: 1, lambda _: b"ok")
    gone = queue.submit("b", lambda: None, lambda _: b"jamais")  # une image purgée
    left = queue.submit("c", lambda: 1, lambda _: b"parti")
    assert left.cancel()
    held.go.set()
    with pytest.raises(ValueError):
        failed.result(5)
    assert drawn.result(5) == b"ok" and gone.result(5) is None
    held = Held(queue)
    never = queue.submit("d", lambda: 1, lambda _: b"jamais")
    queue.close()
    held.go.set()
    assert never.cancelled()


def test_one_motion_is_searched_at_a_time_in_both_processes(tmp_path: Path) -> None:
    lock = tmp_path / "tiles" / "motion.lock"
    stores = [MotionStore(lock_path=lock), MotionStore(lock_path=lock)]  # un par processus
    dry = RadarFrame(end=shower().end, classes=np.zeros((EUROPE.rows, EUROPE.cols), np.uint8), area=EUROPE)
    guard = threading.Lock()
    running, most, loads = 0, 0, 0

    def load() -> tuple[RadarFrame, RadarFrame]:
        nonlocal running, most, loads
        with guard:
            running += 1
            loads += 1
            most = max(most, running)
        time.sleep(0.05)
        with guard:
            running -= 1
        return dry, dry

    def ask(n: int) -> MotionField | None:
        return stores[n % 2].fetch((n % 4 // 2,), tmp_path / f"{n % 4 // 2}.npz", EUROPE, load)

    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(ask, range(8)))
    assert all(f is not None for f in found)
    assert most == 1 and loads == 2  # deux paires, demandées par deux fils de chaque processus


def test_a_motion_on_disk_does_not_wait_for_a_search(tmp_path: Path) -> None:
    path = tmp_path / "motion.npz"
    path.write_bytes(MotionField(EUROPE, 8000.0, None, None).dump())
    store = MotionStore(lock_path=tmp_path / "motion.lock")
    with store._searching:
        assert store.fetch(("k",), path, EUROPE, lambda: None) is not None


def test_an_unusable_lock_does_not_prevent_the_search(tmp_path: Path) -> None:
    (tmp_path / "motion.lock").mkdir()
    dry = RadarFrame(end=shower().end, classes=np.zeros((EUROPE.rows, EUROPE.cols), np.uint8), area=EUROPE)
    assert MotionStore(lock_path=tmp_path / "motion.lock").fetch(("k",), None, EUROPE, lambda: (dry, dry)) is not None


@pytest.mark.parametrize("shape", [(16, 24), (17, 23), (9, 8), (3, 5)])
def test_an_image_is_reduced_to_the_highest_code_of_each_block(shape: tuple[int, int]) -> None:
    codes = np.random.default_rng(1).integers(0, 250, shape).astype(np.uint8)
    frame = RadarFrame(end=shower().end, codes=codes, area=EUROPE)
    for factor in (2, 4, 8):
        rows, cols = -(-shape[0] // factor), -(-shape[1] // factor)
        expected = [[codes[r * factor : (r + 1) * factor, c * factor : (c + 1) * factor].max() for c in range(cols)] for r in range(rows)]
        assert np.array_equal(frame.pooled(factor), expected)


@pytest.mark.parametrize("area", [EUROPE, NORTH_AMERICA])
def test_a_position_read_between_the_nodes_is_the_exact_one(area) -> None:
    for z in range(MIN_ZOOM, 11):
        x, y, _, _ = tile_of(*((60.0, 40.0) if area is EUROPE else (30.0, -120.0)), z)
        lon, lat = _tile_lonlat_1d(z, x, y)
        exact = Points(lon, lat).on(area)
        near = _NodePoints(_nodes(lon)[None, :], _nodes(lat)[:, None]).on(area)
        pixel = np.hypot(np.diff(exact[0], axis=1), np.diff(exact[1], axis=1)).min()
        assert max(np.abs(a - b).max() for a, b in zip(exact, near, strict=True)) < 0.02 * pixel


def test_nothing_is_drawn_outside_the_area() -> None:
    motion = MotionField(EUROPE, 8000.0, np.full((2, 550, 475), 5000.0, np.float32), np.full((2, 550, 475), -5000.0, np.float32))
    wet = RadarFrame(end=shower().end, classes=np.full((EUROPE.rows, EUROPE.cols), 9, np.uint8), area=EUROPE)
    inside = tile_of(*CENTRE, MIN_ZOOM)
    n = 2**MIN_ZOOM
    drawn = {
        (x, y) for x in range(n) for y in range(n) if computed_tile_png(motion, reader(wet, MIN_ZOOM), reader(wet, MIN_ZOOM), 0.5, MIN_ZOOM, x, y) != TRANSPARENT_TILE
    }
    # l'Europe seulement : rien à l'autre bout du monde, où la projection d'OPERA n'est plus lisse
    assert (inside[0], inside[1]) in drawn and all(3 <= x <= 5 and 1 <= y <= 3 for x, y in drawn)


def europe_with_two_images(client) -> dict:
    radars = client.app.state.radars
    for minutes in (0, 5):
        radars["europe"].store.save(shower(2.4 * minutes, minutes))
        radars["france"].store.save(france_frame(end=shower(minutes=minutes).end))
    save_covered(Path(radars["france"].store.directory) / COVERAGE_FILE, western_coverage())
    return radars


def test_the_stamp_of_a_complete_image_is_known_without_reading_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with api_client(tmp_path) as client:
        radars = europe_with_two_images(client)
        merged = client.app.state.radar_views["europe"]
        coverage = Path(radars["france"].store.directory) / COVERAGE_FILE

        def same() -> int:
            stamp = merged.complete_stamp(EPOCH)
            assert stamp is not None and stamp == merged.resolve_served(EPOCH, 1).stamp
            return stamp

        stamps = {same()}
        mask = coverage.read_bytes()
        coverage.unlink()
        stamps.add(same())
        coverage.write_bytes(mask)
        radars["france"].store._path(EPOCH).unlink()
        stamps.add(same())
        assert len(stamps) == 3
        for name in ("europe", "france"):
            monkeypatch.setattr(radars[name].store, "load", lambda _: pytest.fail("image lue"))
        assert merged.complete_stamp(EPOCH) in stamps
        radars["europe"].store._path(EPOCH).unlink()
        assert merged.complete_stamp(EPOCH) is None


def test_a_computed_tile_on_disk_is_served_without_reading_the_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with api_client(tmp_path) as client:
        radars = europe_with_two_images(client)
        url = address(client, EPOCH, EPOCH + STEP, EPOCH + 60)
        first = client.get(url)
        assert first.status_code == 200
        for name in ("europe", "france"):
            monkeypatch.setattr(radars[name].store, "load", lambda _: pytest.fail("image lue"))
        assert client.get(url).content == first.content


def test_too_many_computed_tiles_is_a_503(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        europe_with_two_images(client)
        client.app.state.radar_computing._max_wait_s = -1.0
        r = client.get(address(client, EPOCH, EPOCH + STEP, EPOCH + 60))
        assert r.status_code == 503 and r.headers["retry-after"] == "5"
