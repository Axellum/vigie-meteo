"""Mosaïque d'Europe fusionnée : la lame d'eau de Météo-France là où elle voit, OPERA ailleurs (voir `app/radar_merge.py`)."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.collectors.radar import RadarStore
from app.config import Settings
from app.main import create_app
from app.radar_grid import METROPOLE, NODATA, TILE, RadarFrame, project, tile_png
from app.radar_merge import (
    CHOICES_DIR,
    COVERAGE_FILE,
    OPERA_SHIFT,
    FranceCoverage,
    MergedEurope,
    load_covered,
    merged_classes,
    merged_tile_png,
    save_covered,
    shift_opera,
)
from app.radar_world import EUROPE, project_opera
from tests.radar_h5 import make_h5
from tests.test_radar import EPOCH, doc, make_collector, read_png

END = datetime.fromtimestamp(EPOCH, tz=UTC)
PARIS = (48.8566, 2.3522)
ROME = (41.9, 12.5)
ZOOM = 8


def europe_frame(*spots: tuple[tuple[float, float], int], half: int = 12, end: datetime = END) -> RadarFrame:
    """Une image d'OPERA sèche, avec de la pluie (classe donnée) autour de chaque point."""
    classes = np.zeros((EUROPE.rows, EUROPE.cols), dtype=np.uint8)
    for (lat, lon), cls in spots:
        x, y = project_opera(lat, lon)
        col, row = int(x // EUROPE.pixel_m), int((EUROPE.top_m - y) // EUROPE.pixel_m)
        classes[row - half : row + half + 1, col - half : col + half + 1] = cls
    return RadarFrame(end=end, classes=classes, area=EUROPE)


def france_frame(*spots: tuple[tuple[float, float], int], half: int = 24, end: datetime = END) -> RadarFrame:
    classes = np.zeros((METROPOLE.rows, METROPOLE.cols), dtype=np.uint8)
    for (lat, lon), cls in spots:
        x, y = project(lat, lon)
        col, row = int(x // METROPOLE.pixel_m), int((METROPOLE.top_m - y) // METROPOLE.pixel_m)
        classes[row - half : row + half + 1, col - half : col + half + 1] = cls
    return RadarFrame(end=end, classes=classes, area=METROPOLE)


def western_coverage() -> np.ndarray:
    """Un masque de couverture à 500 m : mesuré sur toute la moitié ouest de la grille de la métropole, rien à l'est."""
    mask = np.zeros((METROPOLE.rows, METROPOLE.cols), dtype=bool)
    mask[:, : METROPOLE.cols // 2] = True
    return mask


def tile_of(lat: float, lon: float, z: int = ZOOM) -> tuple[int, int, int, int]:
    n = 2**z
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return int(fx), int(fy), int((fx % 1) * TILE), int((fy % 1) * TILE)


def class_at(image: np.ndarray, px: int, py: int) -> int:
    return int(image[py, px])


# ------------------------------------------------------------------------------------------------ recalage


def test_opera_is_lowered_by_one_class_and_the_lightest_one_goes_dry() -> None:
    classes = np.array([0, 1, 2, 5, 9], dtype=np.uint8)
    assert OPERA_SHIFT == 1
    assert shift_opera(classes).tolist() == [0, 0, 1, 4, 8]


# ------------------------------------------------------------------------------------------------ couverture


def test_coverage_weight_is_full_inside_nil_outside_and_never_jumps() -> None:
    coverage = FranceCoverage.from_mask(western_coverage())
    middle = coverage.weight.shape[0] // 2
    row = coverage.weight[middle].astype(float) / 255.0
    covered = coverage.covered[middle]
    assert row[300] == 1.0 and row[-300] == 0.0 and covered[300] and not covered[-300]
    # une descente régulière de 1 à 0 : aucune marche de plus de 20 % d'un kilomètre au suivant
    assert (np.diff(row[300:]) <= 1e-9).all() and np.abs(np.diff(row)).max() < 0.2
    # la lame d'eau ne compte plus pleinement à moins de ~25 km du bord de ce qu'elle mesure (elle y sous-estime la pluie)
    assert np.flatnonzero(covered)[-1] - np.flatnonzero(row == 1.0)[-1] >= 25


def test_coverage_is_given_with_the_mask_of_the_file_only_when_every_pixel_is_measured() -> None:
    mask = np.ones((METROPOLE.rows, METROPOLE.cols), dtype=bool)
    mask[1000:1002, 1000:1002] = False  # un trou de 1 km
    coverage = FranceCoverage.from_mask(mask)
    assert not coverage.covered[500, 500] and coverage.covered[200, 200]


def test_coverage_file_round_trip_and_refusal(tmp_path: Path) -> None:
    mask = np.random.default_rng(1).random((METROPOLE.rows, METROPOLE.cols)) > 0.4
    path = tmp_path / "radar" / COVERAGE_FILE
    save_covered(path, mask)
    assert np.array_equal(load_covered(path), mask)
    assert not list(path.parent.glob("*.tmp"))
    save_covered(path, mask[:10, :10])
    with pytest.raises(ValueError):
        load_covered(path)


# ------------------------------------------------------------------------------------------------ tuiles


def merged_pixels(europe: RadarFrame, france: RadarFrame | None, coverage: FranceCoverage | None, lat: float, lon: float) -> int:
    x, y, px, py = tile_of(lat, lon)
    image, _ = merged_classes(europe, france, coverage, ZOOM, x, y)
    return class_at(image, px, py)


def test_the_merged_tile_takes_france_where_it_measures_and_opera_lowered_elsewhere() -> None:
    europe = europe_frame((PARIS, 6), (ROME, 6))
    france = france_frame((PARIS, 3))
    coverage = FranceCoverage.from_mask(western_coverage())
    assert merged_pixels(europe, france, coverage, *PARIS) == 3  # la lame d'eau, pas les 6 d'OPERA
    assert merged_pixels(europe, france, coverage, *ROME) == 5  # OPERA, une classe plus bas : 6 - 1


def test_without_a_known_coverage_the_tile_is_opera_as_before() -> None:
    europe = europe_frame((PARIS, 6))
    x, y, _, _ = tile_of(*PARIS)
    assert merged_tile_png(europe, france_frame((PARIS, 3)), None, ZOOM, x, y) == tile_png(europe, ZOOM, x, y)


def test_without_a_france_image_of_that_date_opera_is_lowered_everywhere() -> None:
    europe = europe_frame((PARIS, 6))
    coverage = FranceCoverage.from_mask(western_coverage())
    assert merged_pixels(europe, None, coverage, *PARIS) == 5


def test_a_tile_without_rain_or_off_the_grids_is_transparent() -> None:
    europe = europe_frame((PARIS, 6))
    coverage = FranceCoverage.from_mask(western_coverage())
    x, y, _, _ = tile_of(0.0, -150.0)
    assert merged_tile_png(europe, france_frame(), coverage, ZOOM, x, y) == tile_png(europe, ZOOM, x, y)
    x, y, px, py = tile_of(*ROME)
    assert read_png(merged_tile_png(europe_frame((ROME, 6)), None, coverage, ZOOM, x, y))[py, px] == 5


def test_the_merged_tile_has_no_seam_where_the_two_radars_meet() -> None:
    """Ciel partout couvert (OPERA 5, lame d'eau 5) : de part et d'autre du bord de la lame d'eau, la classe ne passe que de 4 à 5
    par une transition, jamais d'un trait net de plusieurs classes."""
    europe = RadarFrame(end=END, classes=np.full((EUROPE.rows, EUROPE.cols), 5, dtype=np.uint8), area=EUROPE)
    france = RadarFrame(end=END, classes=np.full((METROPOLE.rows, METROPOLE.cols), 5, dtype=np.uint8), area=METROPOLE)
    coverage = FranceCoverage.from_mask(western_coverage())
    lat = 46.0
    lons = np.linspace(-4.0, 8.0, 241)
    cols = np.array([project(lat, lon)[0] // METROPOLE.pixel_m for lon in lons])
    edge_lon = float(np.interp(METROPOLE.cols // 2, cols, lons))  # le bord est du masque de l'essai
    for z in (6, 7):
        x, y, _, _ = tile_of(lat, edge_lon, z)
        _, _, _, py = tile_of(lat, edge_lon, z)
        row = [merged_classes(europe, france, coverage, z, x + dx, y)[0][py] for dx in range(-2, 3)]
        line = np.concatenate(row).astype(int)
        assert set(np.unique(line)) == {4, 5}  # OPERA abaissé à l'est, la lame d'eau à l'ouest, et rien d'autre entre les deux
        assert np.abs(np.diff(line)).max() <= 1


# ------------------------------------------------------------------------------------------------ la vue servie


def stores(tmp_path: Path) -> tuple[SimpleNamespace, SimpleNamespace]:
    europe = SimpleNamespace(
        store=RadarStore(tmp_path / "europe", 3600, area=EUROPE),
        area=EUROPE,
        source_model="eumetnet-opera-dbzh",
        attribution="Source : EUMETNET OPERA (CC BY 4.0)",
        interval_s=300,
    )
    france = SimpleNamespace(store=RadarStore(tmp_path / "france", 3600), attribution="Source : Météo-France")
    return europe, france


def test_an_europe_image_is_given_once_its_france_image_is_there(tmp_path: Path) -> None:
    europe, france = stores(tmp_path)
    clock = {"now": float(EPOCH + 240)}
    merged = MergedEurope(europe, france, now=lambda: clock["now"])
    europe.store.save(europe_frame())
    assert merged.epochs() == []  # la lame d'eau de cette date n'est pas encore là : l'adresse d'une tuile ne change plus
    france.store.save(france_frame(end=datetime.fromtimestamp(EPOCH + 2, tz=UTC)))  # 2 s d'écart : la même image
    assert merged.epochs() == [EPOCH]
    assert merged.source_model == "eumetnet-opera-dbzh" and "OPERA" in merged.attribution and "Météo-France" in merged.attribution
    assert merged.area is EUROPE and merged.interval_s == 300 and merged.store is merged


def test_without_a_france_image_for_ten_minutes_opera_goes_out_alone(tmp_path: Path) -> None:
    europe, france = stores(tmp_path)
    clock = {"now": float(EPOCH + 240)}
    merged = MergedEurope(europe, france, now=lambda: clock["now"])
    europe.store.save(europe_frame())
    france.store.save(france_frame(end=datetime.fromtimestamp(EPOCH - 600, tz=UTC)))  # la lame d'eau d'avant, 10 min plus tôt
    assert merged.epochs() == []
    clock["now"] = EPOCH + 700
    assert merged.epochs() == [EPOCH]


def test_a_very_late_france_image_never_enters_an_image_already_served(tmp_path: Path) -> None:
    europe, france = stores(tmp_path)
    clock = {"now": float(EPOCH + 700)}
    one, two = (MergedEurope(europe, france, now=lambda: clock["now"]) for _ in range(2))  # les deux processus de la passerelle
    save_covered(tmp_path / "france" / COVERAGE_FILE, western_coverage())
    europe.store.save(europe_frame(((48.0, 2.0), 5)))
    z, x, y, *_ = tile_of(48.0, 2.0)
    alone = one.resolve_served(EPOCH, 1)
    assert alone is not None and alone.france is None

    clock["now"] = EPOCH + 760
    france.store.save(france_frame(((48.0, 2.0), 8)))  # 12 min 40 après : l'adresse a déjà été servie comme immuable
    restarted = MergedEurope(europe, france, now=lambda: clock["now"])
    for process in (one, two, restarted):
        assert EPOCH in process.epochs()
        later = process.resolve_served(EPOCH, 1)
        assert later is not None and later.stamp == alone.stamp == process.complete_stamp(EPOCH) == process.stamp(EPOCH)
        assert later.tile(z, x, y) == alone.tile(z, x, y) == process.tile(EPOCH, z, x, y)
    assert not list((tmp_path / "europe").rglob("*.tmp"))


def test_a_france_image_in_time_stays_in_the_image_and_old_choices_leave(tmp_path: Path) -> None:
    europe, france = stores(tmp_path)
    clock = {"now": float(EPOCH + 240)}
    merged = MergedEurope(europe, france, now=lambda: clock["now"])
    europe.store.save(europe_frame())
    france.store.save(france_frame(end=datetime.fromtimestamp(EPOCH + 2, tz=UTC)))
    early = merged.complete_stamp(EPOCH)
    clock["now"] = EPOCH + 700
    assert merged.complete_stamp(EPOCH) == early
    choices = tmp_path / "europe" / CHOICES_DIR
    assert [p.name for p in choices.iterdir()] == [str(EPOCH)]

    europe.store._path(EPOCH).unlink()
    europe.store.save(europe_frame(end=datetime.fromtimestamp(EPOCH + 300, tz=UTC)))
    clock["now"] = EPOCH + 1200
    assert merged.complete_stamp(EPOCH + 300) is not None
    assert [p.name for p in choices.iterdir()] == [str(EPOCH + 300)]


def test_a_disk_that_refuses_does_not_cost_the_image(tmp_path: Path) -> None:
    europe, france = stores(tmp_path)
    merged = MergedEurope(europe, france, now=lambda: float(EPOCH + 700))
    europe.store.save(europe_frame())
    (tmp_path / "europe" / CHOICES_DIR).write_text("pas un dossier")
    alone = merged.complete_stamp(EPOCH)
    france.store.save(france_frame())
    assert alone is not None and merged.complete_stamp(EPOCH) == alone


def test_the_cache_key_follows_the_images_it_is_made_of(tmp_path: Path) -> None:
    europe, france = stores(tmp_path)
    merged = MergedEurope(europe, france, now=lambda: float(EPOCH + 240))
    europe.store.save(europe_frame())
    assert merged.stamp(EPOCH + 300) is None  # OPERA n'a pas cette image
    alone = merged.stamp(EPOCH)
    assert alone is not None
    france.store.save(france_frame())
    with_france = merged.stamp(EPOCH)
    assert with_france != alone  # la lame d'eau de la date est arrivée
    path = tmp_path / "france" / COVERAGE_FILE
    save_covered(path, western_coverage())
    with_coverage = merged.stamp(EPOCH)
    assert with_coverage not in (alone, with_france)  # la couverture apparaît : les tuiles sont à refaire
    save_covered(path, western_coverage())
    assert merged.stamp(EPOCH) == with_coverage  # une nouvelle couverture, la même : pas toutes les tuiles gardées à refaire


def test_the_served_tile_is_the_merged_one(tmp_path: Path) -> None:
    europe, france = stores(tmp_path)
    merged = MergedEurope(europe, france, now=lambda: float(EPOCH + 240))
    europe.store.save(europe_frame((PARIS, 6), (ROME, 6)))
    france.store.save(france_frame((PARIS, 3)))
    assert merged.tile(EPOCH + 300, 8, 0, 0) is None
    x, y, px, py = tile_of(*PARIS)
    assert read_png(merged.tile(EPOCH, ZOOM, x, y) or b"")[py, px] == 6  # pas encore de couverture : OPERA brut
    save_covered(tmp_path / "france" / COVERAGE_FILE, western_coverage())
    assert read_png(merged.tile(EPOCH, ZOOM, x, y) or b"")[py, px] == 3
    x, y, px, py = tile_of(*ROME)
    assert read_png(merged.tile(EPOCH, ZOOM, x, y) or b"")[py, px] == 5


# ------------------------------------------------------------------------------------------------ le collecteur et les routes


async def test_the_france_collector_writes_where_the_mosaic_measures(tmp_path: Path) -> None:
    data = np.zeros((METROPOLE.rows, METROPOLE.cols), dtype=np.uint16)
    data[:, 2000:] = NODATA

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/produit"):
            return httpx.Response(200, content=make_h5(data))
        return httpx.Response(200, json=doc("2026-11-18T08:25:00Z"))

    collector = make_collector(tmp_path, handler)
    assert await collector.refresh(now=EPOCH + 150) is True
    assert np.array_equal(load_covered(tmp_path / "radar" / COVERAGE_FILE), data != NODATA)


def api_client(tmp_path: Path, **extra: str) -> TestClient:
    cfg = Settings(METEO_DB_PATH=str(tmp_path / "api.db"), METEOFRANCE_API_KEY="secret-mf-token-123", **extra)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    return TestClient(create_app(settings=cfg, http_client=client))


def test_the_europe_routes_serve_the_merged_mosaic(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        radars = client.app.state.radars
        assert isinstance(client.app.state.radar_views["europe"], MergedEurope)
        radars["europe"].store.save(europe_frame((PARIS, 6)))
        radars["france"].store.save(france_frame((PARIS, 3)))
        save_covered(Path(radars["france"].store.directory) / COVERAGE_FILE, western_coverage())
        body = client.get("/v1/radar/europe/frames").json()
        assert body["area"] == "europe" and [f["epoch"] for f in body["frames"]] == [EPOCH]
        assert body["source_model"] == "eumetnet-opera-dbzh" and "Météo-France" in body["attribution"]
        x, y, px, py = tile_of(*PARIS)
        r = client.get(f"/v1/radar/europe/tiles/{EPOCH}/{ZOOM}/{x}/{y}.png")
        assert r.status_code == 200 and "immutable" in r.headers["cache-control"]
        assert read_png(r.content)[py, px] == 3
        # les routes de la métropole sont celles d'avant
        assert [f["epoch"] for f in client.get("/v1/radar/france/frames").json()["frames"]] == [EPOCH]
        # la santé de l'Europe reste celle d'OPERA
        assert client.get("/v1/health").json()["sources"]["opera-radar-europe"]["status"] in {"fresh", "stale"}


def test_europe_is_opera_alone_when_the_metropole_is_not_read(tmp_path: Path) -> None:
    with api_client(tmp_path, METEO_RADAR_AREAS="antilles") as client:
        assert not isinstance(client.app.state.radar_views["europe"], MergedEurope)
        client.app.state.radars["europe"].store.save(europe_frame((PARIS, 6)))
        assert [f["epoch"] for f in client.get("/v1/radar/europe/frames").json()["frames"]] == [EPOCH]


def test_europe_publishes_france_early_then_completes_when_opera_arrives(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        radars = client.app.state.radars
        merged: MergedEurope = client.app.state.radar_views["europe"]
        older = EPOCH - 300
        radars["europe"].store.save(europe_frame((PARIS, 6), (ROME, 6), end=datetime.fromtimestamp(older, tz=UTC)))
        radars["france"].store.save(france_frame((PARIS, 3), end=datetime.fromtimestamp(older, tz=UTC)))
        save_covered(Path(radars["france"].store.directory) / COVERAGE_FILE, western_coverage())

        # Newer France image arrives before OPERA: Europe serves it right away as provisional (X-Radar-Complete: 0, no immutable).
        radars["france"].store.save(france_frame((PARIS, 4), end=END))
        assert merged.epochs() == [older, EPOCH]
        assert merged.is_complete(older) is True
        assert merged.is_complete(EPOCH) is False
        provisional_stamp = merged.stamp(EPOCH)
        assert provisional_stamp is not None

        xp, yp, pxp, pyp = tile_of(*PARIS)
        xr, yr, pxr, pyr = tile_of(*ROME)
        r_fr_prov = client.get(f"/v1/radar/europe/tiles/{EPOCH}/{ZOOM}/{xp}/{yp}.png")
        assert r_fr_prov.status_code == 200
        assert r_fr_prov.headers["x-radar-complete"] == "0"
        assert "immutable" not in r_fr_prov.headers["cache-control"]
        assert read_png(r_fr_prov.content)[pyp, pxp] == 4

        r_it_prov = client.get(f"/v1/radar/europe/tiles/{EPOCH}/{ZOOM}/{xr}/{yr}.png")
        assert r_it_prov.status_code == 200
        assert r_it_prov.headers["x-radar-complete"] == "0"
        assert read_png(r_it_prov.content)[pyr, pxr] == 0  # transparent outside France until OPERA arrives

        # OPERA arrives ~2 min later: stamp changes, tile becomes complete and immutable, Italy shows lowered OPERA (6 -> 5).
        radars["europe"].store.save(europe_frame((PARIS, 6), (ROME, 6), end=END))
        assert merged.is_complete(EPOCH) is True
        assert merged.stamp(EPOCH) != provisional_stamp

        r_fr_done = client.get(f"/v1/radar/europe/tiles/{EPOCH}/{ZOOM}/{xp}/{yp}.png")
        assert r_fr_done.status_code == 200
        assert r_fr_done.headers["x-radar-complete"] == "1"
        assert "immutable" in r_fr_done.headers["cache-control"]
        assert read_png(r_fr_done.content)[pyp, pxp] == 4

        r_it_done = client.get(f"/v1/radar/europe/tiles/{EPOCH}/{ZOOM}/{xr}/{yr}.png")
        assert r_it_done.status_code == 200
        assert r_it_done.headers["x-radar-complete"] == "1"
        assert "immutable" in r_it_done.headers["cache-control"]
        assert read_png(r_it_done.content)[pyr, pxr] == 5


def test_europe_overlap_arrival_and_opera_purge_never_lie_about_completeness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When OPERA arrives while a provisional tile is being rendered, the provisional PNG must keep X-Radar-Complete: 0
    (and never be served on the complete stamp/query); once OPERA purges the epoch after 60 min while France still keeps
    it for 180 min, the tile route must answer 404 instead of regressing to a provisional France-only tile."""
    from datetime import timedelta

    with api_client(tmp_path) as c:
        v: MergedEurope = c.app.state.radar_views["europe"]
        v._now = lambda: float(EPOCH + 180)
        opera, france = v.europe.store, v.france.store
        france.save(france_frame((PARIS, 4)))
        save_covered(france.directory / COVERAGE_FILE, western_coverage())
        x, y, px, py = tile_of(*ROME)
        bare_path = f"/v1/radar/europe/tiles/{EPOCH}/{ZOOM}/{x}/{y}.png"

        tiles = c.app.state.tiles
        fetch = tiles.fetch

        def interleave(*args: object) -> bytes | None:
            png = fetch(*args)  # type: ignore[arg-type]
            opera.save(europe_frame((ROME, 6)))
            return png

        frames_before = c.get("/v1/radar/europe/frames").json()["frames"]
        monkeypatch.setattr(tiles, "fetch", interleave)
        first = c.get(bare_path)
        assert first.status_code == 200
        assert int(read_png(first.content)[py, px]) == 0
        assert first.headers["x-radar-complete"] == "0"
        assert "immutable" not in first.headers["cache-control"]
        assert [(f["epoch"], f["complete"], f["stamp"]) for f in frames_before] == [(EPOCH, False, f"{EPOCH}-0")]

        monkeypatch.setattr(tiles, "fetch", fetch)
        frames_after = c.get("/v1/radar/europe/frames").json()["frames"]
        assert [(f["epoch"], f["complete"], f["stamp"]) for f in frames_after] == [(EPOCH, True, str(EPOCH))]

        second = c.get(bare_path)
        assert second.status_code == 200
        assert int(read_png(second.content)[py, px]) == 5
        assert second.headers["x-radar-complete"] == "1"
        assert "immutable" in second.headers["cache-control"]

        pinned_complete = c.get(f"/v1/radar/europe/tiles/{EPOCH}-1/{ZOOM}/{x}/{y}.png")
        assert pinned_complete.status_code == 200
        assert int(read_png(pinned_complete.content)[py, px]) == 5
        assert "immutable" in pinned_complete.headers["cache-control"]

        # While a newer France frame is still provisional, its complete-pinned URLs (`-1`, `?complete=1`) must 404,
        # while its provisional-pinned URL (`-0`, `?complete=0`) is safely immutable under its own address.
        newer = EPOCH + 300
        france.save(france_frame((PARIS, 4), end=END + timedelta(seconds=300)))
        assert c.get(f"/v1/radar/europe/tiles/{newer}-1/{ZOOM}/{x}/{y}.png").status_code == 404
        assert c.get(f"/v1/radar/europe/tiles/{newer}/{ZOOM}/{x}/{y}.png?complete=1").status_code == 404
        prov_pinned = c.get(f"/v1/radar/europe/tiles/{newer}-0/{ZOOM}/{x}/{y}.png")
        assert prov_pinned.status_code == 200
        assert prov_pinned.headers["x-radar-complete"] == "0"
        assert "immutable" in prov_pinned.headers["cache-control"]

        # Neighbouring timestamps within +-150 s that are not listed in frames must answer 404.
        assert c.get(f"/v1/radar/europe/tiles/{EPOCH + 60}/{ZOOM}/{x}/{y}.png").status_code == 404

        # After 60 min OPERA purges EPOCH while France (180 min) still holds it: EPOCH leaves frames and must 404.
        v._now = lambda: float(EPOCH + 3610)
        opera.save(europe_frame(end=END + timedelta(seconds=3600)))
        opera.purge(EPOCH + 3610)
        france.purge(EPOCH + 3610)
        assert EPOCH not in v.epochs()
        assert c.get(bare_path).status_code == 404


def test_europe_corrupt_opera_file_is_never_marked_complete(tmp_path: Path) -> None:
    """An unreadable OPERA file on disk must never mark a France-only fallback tile as complete or immutable."""
    with api_client(tmp_path) as c:
        v: MergedEurope = c.app.state.radar_views["europe"]
        v._now = lambda: float(EPOCH + 180)
        v.france.store.save(france_frame((PARIS, 4)))
        v.europe.store.save(europe_frame((ROME, 6)))
        v.europe.store._path(EPOCH).write_bytes(b"bad")
        assert v.europe.store.load(EPOCH) is None

        x, y, px, py = tile_of(*ROME)
        res = c.get(f"/v1/radar/europe/tiles/{EPOCH}/{ZOOM}/{x}/{y}.png")
        assert res.status_code == 200
        assert int(read_png(res.content)[py, px]) == 0
        assert res.headers["x-radar-complete"] == "0"
        assert "immutable" not in res.headers["cache-control"]
        assert c.get(f"/v1/radar/europe/tiles/{EPOCH}-1/{ZOOM}/{x}/{y}.png").status_code == 404


def test_europe_keeps_one_hour_france_fallback_when_opera_is_empty(tmp_path: Path) -> None:
    """When OPERA has been empty for > 60 min while France (kept 3 h) continues publishing every 5 min,
    MergedEurope must expose a full 1-hour (3600 s, 12 frames) provisional France-only loop instead of
    truncating to WAIT_FRANCE_S (10 min / 3 frames), while excluding France frames older than 1 h."""
    with api_client(tmp_path) as c:
        v: MergedEurope = c.app.state.radar_views["europe"]
        now = float(EPOCH + 3600)
        v._now = lambda: now
        # Save 14 France frames: 2 older than 1 h (now - 4200, now - 3900) and 12 within the last hour (now - 3300 .. now).
        for k in range(14, -1, -1):
            if k == 12:
                continue  # test exact 12 frames [now - 3300 .. now] plus 2 > 3600 s (k=13 -> 3900 s, k=14 -> 4200 s)
            ts = int(now) - 300 * k
            v.france.store.save(france_frame((PARIS, 4), end=datetime.fromtimestamp(ts, tz=UTC)))
        status = v.frames_status()
        assert len(status) == 12
        assert status == [(int(now) - 300 * k, False) for k in range(11, -1, -1)]
        oldest_kept = int(now) - 3300
        too_old = int(now) - 3900
        xp, yp, pxp, pyp = tile_of(*PARIS)
        r_ok = c.get(f"/v1/radar/europe/tiles/{oldest_kept}-0/{ZOOM}/{xp}/{yp}.png")
        assert r_ok.status_code == 200 and int(read_png(r_ok.content)[pyp, pxp]) == 4
        assert c.get(f"/v1/radar/europe/tiles/{too_old}/{ZOOM}/{xp}/{yp}.png").status_code == 404
