"""Tuiles PNG (radar et PIAF) sur disque : pré-rendues après chaque run PIAF et chaque image radar, servies depuis le disque.

Remplace le cache mémoire de chaque processus (`uvicorn --workers 2` : deux caches de 32 Mo, vides après un redémarrage, et
tout le PIAF redessiné à chaque run). Ici les deux processus partagent le même dossier (`tiles/` à côté de la base) :

    tiles/style-<palette>/piaf/<run>/<échéance>/<z>/<x>/<y>.png
    tiles/style-<palette>/radar/<zone>/<image>-<date du fichier>/<z>/<x>/<y>.png

Tout ce qui décide de l'image est dans le chemin (palette et seuils, run, échéance, image et date d'écriture de son fichier) :
une tuile d'un ancien run ou d'une ancienne image ne peut pas être servie à la place d'une nouvelle. Une tuile transparente
(pas de pluie) est un fichier vide. Les écritures sont atomiques (fichier temporaire puis `os.replace`).

Pré-rendu (banc du 29/11/2026 sur la machine de production, arm64, vraies données) : zooms 3 à 7, un run PIAF de
12 échéances = 744 tuiles en 2,8 s et ~2,3 Mo sur disque (18 échéances en service : ~4,2 s, extrapolé) ; une image radar de la métropole = 146 tuiles en 1,1 s et
~0,23 Mo ; Antilles 30 tuiles en 0,24 s. Il tourne dans un fil à part, de priorité basse ; les zooms au-delà sont dessinés
à la première demande puis gardés au même endroit. Un verrou de fichier par dossier fait travailler un seul des deux
processus ; `.done` marque un dossier complet.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import shutil
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from app.metrics import record_cache_request, record_prerender
from app.piaf_store import _try_lock, _unlock
from app.radar_grid import MIN_ZOOM, TRANSPARENT_TILE
from app.radar_scale import PALETTE, SMOOTH_PALETTE, THRESHOLDS_MM_H, TileStyle

log = logging.getLogger(__name__)

# Version du rendu : à incrémenter quand la réduction ou l'interpolation des tuiles change (les tuiles déjà dessinées sont jetées).
STYLE_VERSION = 4
# Identifiant du style (version de rendu, palettes et seuils d'intensité) : change si l'un d'eux change, le dossier des tuiles aussi.
STYLE_ID = zlib.crc32(repr((STYLE_VERSION, PALETTE, THRESHOLDS_MM_H, SMOOTH_PALETTE)).encode()) & 0xFFFFFFFF
DONE = ".done"

Bounds = tuple[float, float, float, float]


def tile_range(bounds: Bounds, z: int) -> Iterator[tuple[int, int]]:
    """Les tuiles (x, y) du zoom `z` qui touchent la boîte (ouest, sud, est, nord) en degrés."""
    west, south, east, north = bounds
    n = 2**z

    def column(lon: float) -> int:
        return min(n - 1, max(0, int((lon + 180.0) / 360.0 * n)))

    def row(lat: float) -> int:
        lat = max(-85.05112878, min(85.05112878, lat))
        return min(n - 1, max(0, int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)))

    for x in range(column(west), column(east) + 1):
        for y in range(row(north), row(south) + 1):
            yield x, y


@dataclass
class PrerenderStats:
    """Ce qu'a coûté le pré-rendu d'un dossier (journalisé, et le dernier de chaque sorte dans `/v1/health`)."""

    name: str = ""  # le run PIAF ou l'image radar (époque UTC)
    finished_at: float = 0.0
    tiles: int = 0
    written: int = 0
    empty: int = 0
    png_bytes: int = 0
    seconds: float = 0.0


def _lower_priority() -> None:
    """Le fil du pré-rendu passe derrière les requêtes (Linux : la priorité se règle par fil)."""
    with contextlib.suppress(AttributeError, OSError):
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)  # type: ignore[attr-defined]


class TileStore:
    """Le dossier des tuiles ; `directory` None = coupé (chaque tuile est dessinée à chaque demande)."""

    def __init__(self, directory: str | Path | None, prerender_max_zoom: int = 7) -> None:
        self.directory = Path(directory) if directory is not None else None
        self.root = self.directory / f"style-{STYLE_ID:08x}" if self.directory is not None else None
        self.prerender_max_zoom = prerender_max_zoom

    @property
    def enabled(self) -> bool:
        return self.root is not None

    # ------------------------------------------------------------------------------------------- chemins

    def piaf_run_dir(self, run: int) -> Path:
        assert self.root is not None
        return self.root / "piaf" / str(run)

    def radar_frame_dir(self, area: str, epoch: int, stamp: int) -> Path:
        assert self.root is not None
        return self.root / "radar" / area / f"{epoch}-{stamp}"

    @staticmethod
    def style_dir(base: Path, style: TileStyle) -> Path:
        """Le dossier d'un rendu dans celui d'une image : les tuiles en classes à la racine, les autres à part (même ménage)."""
        return base if style == "classes" else base / style

    @staticmethod
    def tile_path(base: Path, z: int, x: int, y: int) -> Path:
        return base / str(z) / str(x) / f"{y}.png"

    def piaf_tile(self, run: int, epoch: int, z: int, x: int, y: int, style: TileStyle = "classes") -> Path | None:
        return self.tile_path(self.style_dir(self.piaf_run_dir(run) / str(epoch), style), z, x, y) if self.enabled else None

    def radar_tile(self, area: str, epoch: int, stamp: int, z: int, x: int, y: int, style: TileStyle = "classes") -> Path | None:
        return self.tile_path(self.style_dir(self.radar_frame_dir(area, epoch, stamp), style), z, x, y) if self.enabled else None

    def radar_computed_dir(self, area: str, start: tuple[int, int], end: tuple[int, int]) -> Path | None:
        """Le dossier des images calculées entre deux images `(époque, tampon)` : dans celui de la seconde, il part avec elle."""
        return self.radar_frame_dir(area, *end) / "computed" / f"{start[0]}-{start[1]}" if self.enabled else None

    # ------------------------------------------------------------------------------------------- lecture, écriture

    @staticmethod
    def _read_raw(path: Path | None) -> bytes | None:
        """Read a cached tile from disk without recording cache metrics."""
        if path is None:
            return None
        try:
            data = path.read_bytes()
        except OSError:
            return None
        return data or TRANSPARENT_TILE

    @classmethod
    def read(cls, path: Path | None) -> bytes | None:
        """La tuile gardée (un fichier vide = transparente), ou None si elle n'est pas sur disque."""
        data = cls._read_raw(path)
        if path is not None:
            record_cache_request("tile_store", "hit" if data is not None else "miss")
        return data

    @staticmethod
    def write(path: Path, png: bytes) -> None:
        """Écriture atomique ; une erreur de disque n'empêche jamais de servir la tuile (elle sera redessinée)."""
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(b"" if png == TRANSPARENT_TILE else png)
            os.replace(tmp, path)
        except OSError as exc:
            log.debug("tuile non gardée %s : %s", path, exc)
            with contextlib.suppress(OSError):
                tmp.unlink()

    def fetch(self, path: Path | None, render: Callable[[], bytes | None]) -> bytes | None:
        """La tuile du disque, sinon dessinée (`render`) puis gardée. None si `render` ne peut pas la dessiner."""
        cached = self._read_raw(path)
        if cached is not None:
            record_cache_request("tile_store", "hit")
            return cached
        if path is not None:
            record_cache_request("tile_store", "miss")
        png = render()
        if png is not None and path is not None:
            self.write(path, png)
        return png

    # ------------------------------------------------------------------------------------------- pré-rendu

    def prerender(
        self,
        base: Path,
        layers: list[tuple[Path, Callable[[int, int, int], bytes]]],
        bounds: Bounds,
        stop: threading.Event | None = None,
        max_zoom: int | None = None,
    ) -> PrerenderStats | None:
        """Dessine les zooms `MIN_ZOOM`..`max_zoom` (défaut `prerender_max_zoom`) de chaque couche (dossier, fonction de dessin) dans la boîte.

        Un seul processus travaille sur un dossier (verrou de fichier sans attente) ; None si l'autre le fait, si le dossier
        est déjà complet (`.done`) ou si `stop` est posé. Les tuiles déjà sur disque (dessinées à la demande) sont gardées."""
        top = self.prerender_max_zoom if max_zoom is None else max_zoom
        if not self.enabled or top < MIN_ZOOM:
            return None
        try:
            base.mkdir(parents=True, exist_ok=True)
            if (base / DONE).exists():
                return None
            handle = open(base / ".lock", "ab")  # noqa: SIM115 - fermé dans le finally
        except OSError as exc:
            log.warning("tuiles : dossier %s inutilisable (%s)", base, exc)
            return None
        try:
            if not _try_lock(handle):
                return None
            try:
                if (base / DONE).exists():
                    return None
                stats = PrerenderStats()
                started = time.perf_counter()
                for directory, draw in layers:
                    for z in range(MIN_ZOOM, top + 1):
                        for x, y in tile_range(bounds, z):
                            if stop is not None and stop.is_set():
                                return None
                            stats.tiles += 1
                            path = self.tile_path(directory, z, x, y)
                            if path.exists():
                                continue
                            png = draw(z, x, y)
                            self.write(path, png)
                            stats.written += 1
                            if png == TRANSPARENT_TILE:
                                stats.empty += 1
                            else:
                                stats.png_bytes += len(png)
                stats.seconds = time.perf_counter() - started
                stats.finished_at = time.time()
                with contextlib.suppress(OSError):
                    (base / DONE).touch()
                return stats
            finally:
                _unlock(handle)
        finally:
            handle.close()

    # ------------------------------------------------------------------------------------------- ménage

    def drop_piaf_runs_before(self, run: int) -> int:
        """Supprime les dossiers des runs PIAF plus anciens que `run` ; rend leur nombre."""
        return self._drop(self.root / "piaf" if self.root else None, lambda name: int(name) < run)

    def drop_radar_frames(self, area: str, keep: Callable[[int, int], bool]) -> int:
        """Supprime les dossiers des images radar d'une zone que `keep(image, date du fichier)` ne garde pas."""

        def stale(name: str) -> bool:
            epoch, stamp = name.split("-", 1)
            return not keep(int(epoch), int(stamp))

        return self._drop(self.root / "radar" / area if self.root else None, stale)

    def drop_other_styles(self) -> int:
        """Supprime les tuiles d'une ancienne palette (dossiers `style-*` d'un autre style)."""
        if self.directory is None or self.root is None:
            return 0
        current = self.root.name
        return self._drop(self.directory, lambda name: name.startswith("style-") and name != current)

    @staticmethod
    def _drop(parent: Path | None, stale: Callable[[str], bool]) -> int:
        if parent is None or not parent.is_dir():
            return 0
        removed = 0
        for entry in parent.iterdir():
            try:
                if not entry.is_dir() or not stale(entry.name):
                    continue
            except ValueError:
                continue  # un nom qui n'est pas le nôtre : on n'y touche pas
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
        return removed


class Prerenderer:
    """Le fil (un par processus, priorité basse) qui pré-rend les tuiles d'un nouveau run PIAF ou d'une nouvelle image radar."""

    def __init__(self, store: TileStore) -> None:
        self.store = store
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tiles", initializer=_lower_priority)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._piaf_seen: int | None = None
        self.pending: set[Future[None]] = set()
        # Le dernier pré-rendu de chaque sorte (`piaf`, `radar-<zone>`, `computed-<zone>`) fait par ce processus.
        self.last: dict[str, PrerenderStats] = {}

    def submit(self, name: str, job: Callable[[], None]) -> None:
        """Un travail de plus pour ce fil, après ceux déjà demandés."""
        self._submit(name, job)

    def _submit(self, name: str, job: Callable[[], None]) -> None:
        def run() -> None:
            try:
                job()
            except Exception:  # le pré-rendu ne doit jamais faire tomber la passerelle : la tuile sera dessinée à la demande
                log.exception("tuiles : pré-rendu %s en échec", name)

        try:
            future = self._executor.submit(run)
        except RuntimeError:  # fil arrêté (fin du processus)
            return
        with self._lock:
            self.pending.add(future)
        future.add_done_callback(lambda done: self._forget(done))

    def _forget(self, future: Future[None]) -> None:
        with self._lock:
            self.pending.discard(future)

    def _report(self, kind: str, name: str, stats: PrerenderStats | None) -> None:
        if stats is None:
            return
        stats.name = name
        with self._lock:
            self.last[kind] = stats
        record_prerender(kind, stats.seconds, stats.tiles, stats.written, stats.empty)
        log.info(
            "tuiles %s %s : %d tuiles (%d dessinées, %d sans pluie), %.1f s, %d Ko",
            kind, name, stats.tiles, stats.written, stats.empty, stats.seconds, stats.png_bytes // 1024,
        )

    def snapshot_last(self) -> dict[str, PrerenderStats]:
        """Return a thread-safe snapshot of the latest prerender stats per kind."""
        with self._lock:
            return dict(self.last)

    def piaf_run(
        self, run: int, steps: list[tuple[int, Callable[[int, int, int], bytes]]], bounds: Bounds, style: TileStyle = "classes"
    ) -> None:
        """Après un nouveau run PIAF : ses échéances (époque, fonction de dessin), puis les runs plus anciens supprimés."""
        with self._lock:
            if self._piaf_seen is not None and run <= self._piaf_seen:
                return
            self._piaf_seen = run
        if not self.store.enabled:
            return
        base = self.store.piaf_run_dir(run)

        def job() -> None:
            layers = [(self.store.style_dir(base / str(epoch), style), draw) for epoch, draw in steps]
            self._report("piaf", str(run), self.store.prerender(base, layers, bounds, self._stop))
            # Sans pré-rendu (zoom maximal sous `MIN_ZOOM`), aucun dossier n'est jamais « complet » : les anciens partent quand même.
            if (base / DONE).exists() or self.store.prerender_max_zoom < MIN_ZOOM:
                self.store.drop_piaf_runs_before(run)

        self._submit(f"PIAF {run}", job)

    def radar_frame(
        self,
        area: str,
        epoch: int,
        stamp: int,
        draw: Callable[[int, int, int], bytes],
        bounds: Bounds,
        keep: Callable[[int, int], bool],
        style: TileStyle = "classes",
    ) -> None:
        """Après une nouvelle image radar : ses tuiles, puis celles des images purgées (ou réécrites) supprimées."""
        if not self.store.enabled:
            return
        base = self.store.radar_frame_dir(area, epoch, stamp)

        def job() -> None:
            layers = [(self.store.style_dir(base, style), draw)]
            self._report(f"radar-{area}", str(epoch), self.store.prerender(base, layers, bounds, self._stop))
            self.store.drop_radar_frames(area, keep)

        self._submit(f"radar {area} {epoch}", job)

    def computed_images(
        self,
        area: str,
        start: tuple[int, int],
        end: tuple[int, int],
        images: list[tuple[int, Callable[[int, int, int], bytes]]],
        bounds: Bounds,
        max_zoom: int,
        style: TileStyle = "classes",
    ) -> None:
        """Les tuiles des images calculées (époque, fonction de dessin) entre deux images `(époque, tampon)`, dans la boîte. À appeler depuis
        un travail de ce fil (`submit`) : elles partent avec le dossier de la seconde image."""
        base = self.store.radar_computed_dir(area, start, end)
        if base is None:
            return
        layers = [(self.store.style_dir(base / str(epoch), style), draw) for epoch, draw in images]
        self._report(f"computed-{area}", f"{start[0]}-{end[0]}", self.store.prerender(base, layers, bounds, self._stop, max_zoom))

    def wait(self, timeout: float = 30.0) -> None:
        """Attend la fin des pré-rendus en cours (tests)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                pending = list(self.pending)
            if not pending:
                return
            for future in pending:
                with contextlib.suppress(Exception):
                    future.result(timeout=max(0.0, deadline - time.monotonic()))

    def close(self) -> None:
        self._stop.set()
        self._executor.shutdown(wait=False, cancel_futures=True)

