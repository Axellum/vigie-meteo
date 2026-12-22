"""Tuiles sur disque : pré-rendu après un run PIAF ou une image radar, lecture du disque, ménage, aucune tuile d'un ancien run servie.

Aucun appel réseau : les grilles PIAF et les images radar sont construites en mémoire.
"""

from __future__ import annotations

import os
import threading
import zlib
from datetime import timedelta
from functools import partial
from pathlib import Path

import httpx
import numpy as np
import pytest

import app.main as main_module
from app.collectors.meteofrance import PiafRun
from app.piaf_grid import grid_bounds, piaf_tile_png
from app.piaf_store import _try_lock, _unlock
from app.radar_grid import METROPOLE, PALETTE, THRESHOLDS_MM_H, TRANSPARENT_TILE, RadarFrame, tile_png
from app.radar_scale import CODE_TO_CLASS, SMOOTH_INDEX
from app.tile_store import DONE, STYLE_ID, STYLE_VERSION, Prerenderer, TileStore, tile_range
from tests.radar_h5 import make_h5
from tests.test_piaf_tiles import PARIS, RUN_TIME, api_client, make_piaf_grid, make_wcs_handler, read_png
from tests.test_piaf_tiles import place_in_tile as piaf_place
from tests.test_radar import EPOCH, doc, frame_with_rain_at, make_collector
from tests.test_radar import api_client as radar_api_client
from tests.test_radar import place_in_tile as radar_place
from tests.test_radar import read_png as radar_read_png

PIAF_BOUNDS = (-6.0, 41.0, 10.5, 51.5)


def count_renders(monkeypatch: pytest.MonkeyPatch, name: str) -> list[int]:
    renders: list[int] = []
    real = getattr(main_module, name)

    def counting(*args, **kwargs):  # type: ignore[no-untyped-def]
        renders.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(main_module, name, counting)
    return renders


# ------------------------------------------------------------------------------------------------ le dossier seul


def test_tile_range_covers_the_box_zoom_by_zoom() -> None:
    counts = {z: len(list(tile_range(PIAF_BOUNDS, z))) for z in range(3, 8)}
    assert counts == {3: 2, 4: 2, 5: 4, 6: 12, 7: 42}  # les 62 tuiles par échéance du banc du 29/11/2026
    tx, ty, _, _ = piaf_place(*PARIS, 7)
    assert (tx, ty) in set(tile_range(PIAF_BOUNDS, 7))


def test_a_transparent_tile_is_an_empty_file_and_reads_back_as_the_transparent_png(tmp_path: Path) -> None:
    store = TileStore(tmp_path)
    path = store.piaf_tile(1000, 1300, 8, 130, 90)
    assert path is not None and STYLE_ID and f"style-{STYLE_ID:08x}" in str(path)
    legacy_style_id = zlib.crc32(repr((PALETTE, THRESHOLDS_MM_H)).encode()) & 0xFFFFFFFF
    assert STYLE_VERSION >= 2 and STYLE_ID != legacy_style_id
    assert store.read(path) is None
    store.write(path, TRANSPARENT_TILE)
    assert path.stat().st_size == 0 and store.read(path) == TRANSPARENT_TILE
    store.write(path, b"png")
    assert store.read(path) == b"png"
    assert not [p for p in path.parent.iterdir() if p.name.endswith(".tmp")]


def test_fetch_draws_once_then_reads_the_disk_and_a_store_without_folder_draws_every_time(tmp_path: Path) -> None:
    calls: list[int] = []

    def draw() -> bytes:
        calls.append(1)
        return b"png"

    store = TileStore(tmp_path)
    path = store.radar_tile("france", EPOCH, 5, 8, 130, 90)
    assert store.fetch(path, draw) == b"png" and store.fetch(path, draw) == b"png" and len(calls) == 1
    assert store.fetch(store.radar_tile("france", EPOCH, 5, 8, 130, 91), lambda: None) is None  # rien à dessiner : rien d'écrit

    off = TileStore(None)
    assert not off.enabled and off.piaf_tile(1, 2, 3, 4, 5) is None
    for _ in range(2):
        assert off.fetch(None, draw) == b"png"
    assert len(calls) == 3


def test_prerender_writes_every_zoom_once_and_marks_the_folder_done(tmp_path: Path) -> None:
    store = TileStore(tmp_path, prerender_max_zoom=6)
    wet = make_piaf_grid(rain_at=PARIS, mm_5min=0.4, half=40)
    base = store.piaf_run_dir(1000)
    stats = store.prerender(base, [(base / "1300", partial(piaf_tile_png, wet))], grid_bounds(wet))
    assert stats is not None and stats.tiles == stats.written == 2 + 2 + 4 + 12
    assert 0 < stats.empty < stats.tiles and stats.png_bytes > 0
    assert (base / DONE).exists()
    tx, ty, px, py = piaf_place(*PARIS, 6)
    assert read_png(store.read(store.piaf_tile(1000, 1300, 6, tx, ty)))[py, px] == 5  # type: ignore[arg-type]
    assert store.read(store.piaf_tile(1000, 1300, 7, *piaf_place(*PARIS, 7)[:2])) is None  # au-delà du zoom 6 : à la demande
    # Déjà complet : rien n'est redessiné
    assert store.prerender(base, [(base / "1300", partial(piaf_tile_png, wet))], grid_bounds(wet)) is None


def test_prerender_skips_a_folder_the_other_process_holds_and_stops_when_asked(tmp_path: Path) -> None:
    store = TileStore(tmp_path, prerender_max_zoom=5)
    dry = make_piaf_grid()
    base = store.piaf_run_dir(1000)
    base.mkdir(parents=True)
    with open(base / ".lock", "ab") as other:
        assert _try_lock(other)
        try:
            assert store.prerender(base, [(base / "1300", partial(piaf_tile_png, dry))], PIAF_BOUNDS) is None
        finally:
            _unlock(other)
    stop = threading.Event()
    stop.set()
    assert store.prerender(base, [(base / "1300", partial(piaf_tile_png, dry))], PIAF_BOUNDS, stop) is None
    assert not (base / DONE).exists()
    assert TileStore(tmp_path, prerender_max_zoom=0).prerender(base, [], PIAF_BOUNDS) is None  # pré-rendu coupé


def test_housekeeping_drops_older_runs_purged_images_and_other_styles(tmp_path: Path) -> None:
    store = TileStore(tmp_path)
    for run in (1000, 1300, 1600):
        store.write(store.piaf_tile(run, run + 300, 3, 4, 2), b"png")  # type: ignore[arg-type]
    for epoch, stamp in ((EPOCH, 1), (EPOCH + 300, 2), (EPOCH + 300, 3)):
        store.write(store.radar_tile("france", epoch, stamp, 3, 4, 2), b"png")  # type: ignore[arg-type]
    old_style = tmp_path / "style-00000000"
    old_style.mkdir()
    (tmp_path / "ailleurs").mkdir()  # un dossier qui n'est pas à nous : gardé

    assert store.drop_piaf_runs_before(1600) == 2
    assert sorted(p.name for p in (store.root / "piaf").iterdir()) == ["1600"]  # type: ignore[operator]
    assert store.drop_radar_frames("france", lambda epoch, stamp: (epoch, stamp) == (EPOCH + 300, 3)) == 2
    assert [p.name for p in (store.root / "radar" / "france").iterdir()] == [f"{EPOCH + 300}-3"]  # type: ignore[operator]
    assert store.drop_other_styles() == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ailleurs", store.root.name]  # type: ignore[union-attr]


# ------------------------------------------------------------------------------------------------ routes PIAF


def test_piaf_tile_is_drawn_once_then_served_from_the_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    renders = count_renders(monkeypatch, "piaf_tile_png")
    dry = make_piaf_grid(rain_at=None)
    wet = make_piaf_grid(rain_at=PARIS, mm_5min=0.4, half=4)
    with api_client(tmp_path, []) as client:
        client.app.state.now_collector._run = PiafRun(run=RUN_TIME, steps=[dry, wet, *[dry] * 10])
        client.app.state.now_collector._clock = (RUN_TIME + timedelta(minutes=12)).timestamp
        run_epoch = int(RUN_TIME.timestamp())
        wet_epoch = int((RUN_TIME + timedelta(minutes=10)).timestamp())
        tx, ty, px, py = piaf_place(*PARIS, 8)
        url = f"/v1/rain-nowcast/tiles/{wet_epoch}/8/{tx}/{ty}.png"

        first = client.get(f"{url}?run={run_epoch}")
        second = client.get(f"{url}?run={run_epoch}")
        assert len(renders) == 1
        assert second.content == first.content and read_png(first.content)[py, px] == 5
        assert (tmp_path / "tiles" / f"style-{STYLE_ID:08x}" / "piaf" / str(run_epoch) / str(wet_epoch) / "8").is_dir()
        # Les en-têtes sont ceux d'avant, tuile lue sur disque comprise
        for r in (first, second):
            assert r.headers["cache-control"] == "public, max-age=3600, immutable"
            assert r.headers["x-piaf-run"] == str(run_epoch)
        # Sans `run` dans l'adresse : la même image du disque, mais gardée 60 s seulement
        other = client.get(url)
        assert len(renders) == 1 and other.content == first.content
        assert other.headers["cache-control"] == "public, max-age=60" and other.headers["x-piaf-run"] == str(run_epoch)


def test_a_newer_piaf_run_never_serves_the_tile_of_the_older_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    renders = count_renders(monkeypatch, "piaf_tile_png")
    dry = make_piaf_grid(rain_at=None)
    wet = make_piaf_grid(rain_at=PARIS, mm_5min=0.4, half=4)
    with api_client(tmp_path, []) as client:
        collector = client.app.state.now_collector
        # Run de 12 h : son échéance de 12 h 10 est pluvieuse.
        collector._run = PiafRun(run=RUN_TIME, steps=[dry, wet, *[dry] * 10])
        collector._clock = (RUN_TIME + timedelta(minutes=12)).timestamp
        epoch = int((RUN_TIME + timedelta(minutes=10)).timestamp())
        tx, ty, px, py = piaf_place(*PARIS, 8)
        url = f"/v1/rain-nowcast/tiles/{epoch}/8/{tx}/{ty}.png"
        assert read_png(client.get(url).content)[py, px] == 5

        # Le run de 12 h 05 redessine le même instant (12 h 10 = son échéance +5 min) : sec.
        newer = RUN_TIME + timedelta(minutes=5)
        collector._run = PiafRun(run=newer, steps=[dry] * 12)
        r_new = client.get(f"{url}?run={int(newer.timestamp())}")
        assert r_new.content == TRANSPARENT_TILE and r_new.headers["x-piaf-run"] == str(int(newer.timestamp()))
        assert len(renders) == 2  # redessinée, pas relue dans le dossier de l'ancien run

        # Le deuxième processus tient encore l'ancien run : il sert la sienne, pas celle du nouveau.
        collector._run = PiafRun(run=RUN_TIME, steps=[dry, wet, *[dry] * 10])
        again = client.get(url)
        assert read_png(again.content)[py, px] == 5 and again.headers["x-piaf-run"] == str(int(RUN_TIME.timestamp()))
        # Et l'adresse du nouveau run sert toujours la tuile du nouveau run, lue sur disque, même avec l'ancien en mémoire.
        assert client.get(f"{url}?run={int(newer.timestamp())}").content == TRANSPARENT_TILE and len(renders) == 2


def test_a_prerendered_piaf_tile_is_served_without_a_run_in_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Juste après un redémarrage, ou dans le processus qui n'a pas encore relu le run : la tuile du disque, sans attendre."""
    wet = make_piaf_grid(rain_at=PARIS, mm_5min=0.4, half=4)
    run = PiafRun(run=RUN_TIME, steps=[wet] * 12)
    calls: list[httpx.Request] = []
    with api_client(tmp_path, calls, METEO_TILES_PRERENDER_MAX_ZOOM=4) as client:
        prerenderer: Prerenderer = client.app.state.prerenderer
        main_module.prerender_piaf(prerenderer, run)
        prerenderer.wait()
        assert prerenderer.last["piaf"].tiles == 12 * (2 + 2) and prerenderer.last["piaf"].name == str(int(RUN_TIME.timestamp()))
        shown = client.get("/v1/health").json()["tile_prerender"]["piaf"]
        assert shown["tiles"] == 48 and shown["source"] == str(int(RUN_TIME.timestamp())) and shown["finished_at"]
        renders = count_renders(monkeypatch, "piaf_tile_png")
        assert client.app.state.now_collector.current_run() is None
        tx, ty, _, _ = piaf_place(*PARIS, 4)
        epoch = int(run.step_time(3).timestamp())
        r = client.get(f"/v1/rain-nowcast/tiles/{epoch}/4/{tx}/{ty}.png?run={int(RUN_TIME.timestamp())}&style=smooth")
        assert r.status_code == 200 and r.content != TRANSPARENT_TILE and not renders and not calls
        assert r.headers["cache-control"] == "public, max-age=3600, immutable"
        assert r.headers["x-piaf-run"] == str(int(RUN_TIME.timestamp()))
        # Un zoom non pré-rendu attend le run, comme avant (ici : pas de run publié, 503)
        assert client.get(f"/v1/rain-nowcast/tiles/{epoch}/5/0/0.png?run={int(RUN_TIME.timestamp())}").status_code == 503


def test_a_new_piaf_run_is_prerendered_and_the_previous_one_is_dropped(tmp_path: Path) -> None:
    store = TileStore(tmp_path, prerender_max_zoom=3)
    prerenderer = Prerenderer(store)
    dry = make_piaf_grid()
    try:
        for minutes in (0, 5):
            run = PiafRun(run=RUN_TIME + timedelta(minutes=minutes), steps=[dry] * 2)
            main_module.prerender_piaf(prerenderer, run)
            main_module.prerender_piaf(prerenderer, run)  # le même run vu deux fois : un seul pré-rendu
            prerenderer.wait()
        newer = int((RUN_TIME + timedelta(minutes=5)).timestamp())
        assert [p.name for p in (store.root / "piaf").iterdir()] == [str(newer)]  # type: ignore[operator]
        assert (store.piaf_run_dir(newer) / DONE).exists() and prerenderer.last["piaf"].name == str(newer)
        # Un run plus ancien qui revient (l'autre processus en retard) n'est pas redessiné
        main_module.prerender_piaf(prerenderer, PiafRun(run=RUN_TIME, steps=[dry] * 2))
        prerenderer.wait()
        assert not store.piaf_run_dir(int(RUN_TIME.timestamp())).exists()
    finally:
        prerenderer.close()


@pytest.mark.parametrize("max_zoom", [0, 2])
def test_without_prerender_the_tiles_of_older_runs_are_dropped_too(tmp_path: Path, max_zoom: int) -> None:
    store = TileStore(tmp_path, prerender_max_zoom=max_zoom)
    prerenderer = Prerenderer(store)
    try:
        for minutes in (0, 5):
            run = RUN_TIME + timedelta(minutes=minutes)
            epoch = int(run.timestamp())
            main_module.prerender_piaf(prerenderer, PiafRun(run=run, steps=[make_piaf_grid()] * 2))
            prerenderer.wait()
            store.write(store.piaf_tile(epoch, epoch + 300, 3, 4, 2), b"png")  # type: ignore[arg-type]
        assert [p.name for p in (store.root / "piaf").iterdir()] == [str(epoch)]  # type: ignore[operator]
    finally:
        prerenderer.close()


def test_a_downloaded_piaf_run_is_handed_to_the_prerender(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    with api_client(tmp_path, calls, handler=make_wcs_handler(), METEO_TILES_PRERENDER_MAX_ZOOM=3) as client:
        collector = client.app.state.now_collector
        prerenderer: Prerenderer = client.app.state.prerenderer
        seen: list[PiafRun] = []

        def hook(run: PiafRun) -> None:
            seen.append(run)
            main_module.prerender_piaf(prerenderer, run)

        collector.on_new_run = hook
        assert client.get("/v1/rain-nowcast/frames").status_code == 200
        assert client.get("/v1/rain-nowcast/frames").status_code == 200  # même run : pas d'autre pré-rendu
        prerenderer.wait()
        assert len(seen) == 1
        assert (client.app.state.tiles.piaf_run_dir(int(seen[0].run.timestamp())) / DONE).exists()


# ------------------------------------------------------------------------------------------------ routes radar


def test_radar_tile_is_drawn_once_then_served_from_the_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    renders = count_renders(monkeypatch, "tile_png")
    with radar_api_client(tmp_path) as client:
        client.app.state.radar.store.save(frame_with_rain_at(*PARIS, half=12))
        x, y, px, py = radar_place(*PARIS, 8)
        first = client.get(f"/v1/radar/tiles/{EPOCH}/8/{x}/{y}.png")
        second = client.get(f"/v1/radar/tiles/{EPOCH}/8/{x}/{y}.png")
        assert len(renders) == 1
        assert second.content == first.content and radar_read_png(first.content)[py, px] == 5
        for r in (first, second):
            assert r.headers["cache-control"] == "public, max-age=86400, immutable"
        # La même adresse sur une zone sans image ne reprend pas la tuile de la métropole
        assert client.get(f"/v1/radar/antilles/tiles/{EPOCH}/8/{x}/{y}.png").status_code == 404


def test_the_two_styles_of_a_tile_are_kept_apart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    renders = count_renders(monkeypatch, "tile_png")
    with radar_api_client(tmp_path) as client:
        client.app.state.radar.store.save(frame_with_rain_at(*PARIS, half=12))
        x, y, _, _ = radar_place(*PARIS, 8)
        url = f"/v1/radar/tiles/{EPOCH}/8/{x}/{y}.png"
        default, classes, smooth = (client.get(url + query) for query in ("", "?style=classes", "?style=smooth"))
        assert default.content == classes.content != smooth.content and smooth.headers["cache-control"] == default.headers["cache-control"]
        assert client.get(f"{url}?style=smooth").content == smooth.content and len(renders) == 2
        assert client.get(f"{url}?style=other").status_code == 422


def test_a_new_radar_image_or_a_rewritten_one_never_serves_the_old_tile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    renders = count_renders(monkeypatch, "tile_png")
    with radar_api_client(tmp_path) as client:
        store = client.app.state.radar.store
        wet = frame_with_rain_at(*PARIS, half=12)
        store.save(wet)
        x, y, px, py = radar_place(*PARIS, 8)
        url = f"/v1/radar/tiles/{EPOCH}/8/{x}/{y}.png"
        assert radar_read_png(client.get(url).content)[py, px] == 5

        # Une image plus récente : une autre adresse, donc un autre dossier
        store.save(RadarFrame(end=wet.end + timedelta(minutes=5), classes=np.zeros_like(wet.classes)))
        later = client.get(f"/v1/radar/tiles/{EPOCH + 300}/8/{x}/{y}.png")
        assert later.content == TRANSPARENT_TILE and len(renders) == 2

        # La même image réécrite (autre contenu, fichier plus récent) : la date du fichier change le dossier
        store.save(frame_with_rain_at(*PARIS, cls=7, half=12))
        path = store._path(EPOCH)
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 5_000_000_000))
        store._memory.clear()
        assert radar_read_png(client.get(url).content)[py, px] == 7
        assert len(renders) == 3


def test_a_purged_radar_image_is_a_404_even_if_its_tile_is_on_disk(tmp_path: Path) -> None:
    with radar_api_client(tmp_path) as client:
        store = client.app.state.radar.store
        store.save(frame_with_rain_at(*PARIS, half=12))
        x, y, _, _ = radar_place(*PARIS, 8)
        url = f"/v1/radar/tiles/{EPOCH}/8/{x}/{y}.png"
        assert client.get(url).status_code == 200
        store.purge(now=EPOCH + 10 * 86400)
        assert client.get(url).status_code == 404


def test_a_new_radar_image_is_prerendered_and_purged_images_lose_their_tiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with radar_api_client(tmp_path) as client:
        radar = client.app.state.radar
        prerenderer: Prerenderer = client.app.state.prerenderer
        tiles: TileStore = client.app.state.tiles
        tiles.prerender_max_zoom = 5
        first = frame_with_rain_at(*PARIS, half=12)
        radar.store.save(first)
        main_module.prerender_latest_radar(prerenderer, radar)  # comme au démarrage
        prerenderer.wait()
        stats = prerenderer.last["radar-france"]
        assert stats.name == str(EPOCH)
        assert stats.tiles == sum(len(list(tile_range(METROPOLE.bounds, z))) for z in (3, 4, 5)) and stats.empty < stats.tiles

        renders = count_renders(monkeypatch, "tile_png")
        x, y, px, py = radar_place(*PARIS, 5)
        r = client.get(f"/v1/radar/tiles/{EPOCH}/5/{x}/{y}.png?style=smooth")
        assert r.status_code == 200 and not renders
        assert radar_read_png(r.content)[py, px] in SMOOTH_INDEX[:, CODE_TO_CLASS == 5]

        # L'image suivante arrive, la première est purgée : son dossier part après le pré-rendu de la nouvelle
        second = RadarFrame(end=first.end + timedelta(minutes=5), classes=first.classes)
        radar.store.save(second)
        radar.store.keep_seconds = 60
        radar.store.purge(now=second.epoch)
        main_module.prerender_radar(prerenderer, radar, second, radar.store.stamp(second.epoch))
        prerenderer.wait()
        names = [p.name for p in (tiles.root / "radar" / "france").iterdir()]  # type: ignore[operator]
        assert names == [f"{second.epoch}-{radar.store.stamp(second.epoch)}"]


async def test_a_downloaded_radar_image_is_handed_to_the_prerender(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/produit"):
            return httpx.Response(200, content=make_h5())
        return httpx.Response(200, json=doc("2026-11-18T08:25:00Z"))

    collector = make_collector(tmp_path, handler)
    seen: list[tuple[int, int]] = []
    collector.on_new_frame = lambda frame, stamp: seen.append((frame.epoch, stamp))
    assert await collector.refresh(now=EPOCH + 150) is True
    assert seen == [(EPOCH, collector.store.stamp(EPOCH))]

    # Un pré-rendu qui lève ne coûte pas l'image
    other = make_collector(tmp_path / "b", handler)
    other.on_new_frame = lambda frame, stamp: 1 / 0  # type: ignore[func-returns-value]
    assert await other.refresh(now=EPOCH + 150) is True and other.store.epochs() == [EPOCH]


def test_the_radar_drawing_matches_the_on_demand_drawing(tmp_path: Path) -> None:
    """Une tuile pré-rendue est exactement celle que la route aurait dessinée."""
    store = TileStore(tmp_path, prerender_max_zoom=4)
    frame = frame_with_rain_at(*PARIS, half=60)
    base = store.radar_frame_dir("france", frame.epoch, 1)
    assert store.prerender(base, [(base, partial(tile_png, frame))], METROPOLE.bounds) is not None
    for x, y in tile_range(METROPOLE.bounds, 4):
        assert store.read(store.radar_tile("france", frame.epoch, 1, 4, x, y)) == tile_png(frame, 4, x, y)
