"""Images de pluie calculées entre deux images radar mesurées, une par minute, pour une animation qui glisse au lieu de sauter.

Ce ne sont **pas des mesures** : les deux images mesurées qui encadrent l'instant sont déplacées le long du mouvement des averses
(`app/radar_optflow.py`), puis mélangées selon la distance en temps. Les images mesurées ne changent pas et restent à leurs
adresses ; les calculées ont les leurs (`/v1/radar/{area}/computed/...`) et la liste des images les annonce à part (`computed`).

Le mouvement est cherché une seule fois par paire d'images, sur une grille réduite à ~4 km, puis gardé. Une tuile ne déplace que ses
propres pixels : leurs positions sont décalées avant la lecture des images, qui se fait ensuite comme pour une tuile mesurée.

Mesuré le 22/12/2026 sur 9 images d'OPERA et 7 d'ECCC (une image cachée entre deux, 10 et 12 min d'écart, puis comparée à la vraie ;
part commune des pixels à 0,5 mm/h et plus) : 0,79 en Europe contre 0,75 pour un simple fondu, 0,58 contre 0,52 en Amérique du Nord.
Une grille de 2 km gagne moins de 0,02 de plus et coûte huit fois plus. Peu d'images, d'un seul matin : un ordre de grandeur.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.radar_grid import TILE, RadarArea, RadarFrame, SmoothSample, _tile_lonlat_1d, encode_png
from app.radar_optflow import _bilinear_sample, _downsample2x, dense_flow
from app.radar_scale import CODE_LOG_LEVELS, CODE_TO_CLASS, CODE_TO_LOG, EDGE_FULL, TileStyle

log = logging.getLogger(__name__)

STEP_S = 60  # une image calculée par minute
# Entre deux images plus éloignées (une panne de la source), rien n'est calculé : les averses ont trop changé.
MAX_GAP_S = 900
CELL_M = 4000.0  # la grille où le mouvement est cherché
# Part de la grille où il doit pleuvoir pour chercher un mouvement : bien moins que le défaut, fait pour une fenêtre de la taille
# d'un pays, car un continent sec à 99,9 % a encore des averses. Sous ce seuil, les deux images sont seulement fondues.
MIN_WET = 1e-4
# L'image à des points donnés (longitudes, latitudes), dans le rendu continu.
Sampler = Callable[[np.ndarray, np.ndarray], SmoothSample]

# L'intensité (mm/h) de chaque code ; 0 pour le code sec.
_RATE = np.where(np.arange(CODE_TO_LOG.size) > 0, 0.1 * np.expm1(CODE_TO_LOG), 0.0).astype(np.float32)


# Le mouvement varie lentement : il est lu un pixel d'écran sur `_NODE_PX`, puis interpolé (`_SPREAD`, lignes x nœuds) sur la tuile.
_NODE_PX = 4
_NODES = np.arange(0, TILE + _NODE_PX, _NODE_PX)


def _spread() -> np.ndarray:
    at = np.arange(TILE) / _NODE_PX
    low = np.minimum(at.astype(np.int64), _NODES.size - 2)
    table = np.zeros((TILE, _NODES.size))
    table[np.arange(TILE), low] = 1.0 - (at - low)
    table[np.arange(TILE), low + 1] = at - low
    return table


_SPREAD = _spread()


def computed_epochs(start: int, end: int) -> list[int]:
    """Les instants calculés entre deux images mesurées ; aucun si elles sont trop éloignées."""
    return list(range(start + STEP_S, end, STEP_S)) if 0 < end - start <= MAX_GAP_S else []


def _coarse_log(frame: RadarFrame, factor: int) -> np.ndarray:
    """`log1p` de l'intensité moyenne de chaque bloc de l'image, lue par bandes (une image entière en flottants ferait 67 Mo)."""
    codes = frame.codes
    rows, cols = codes.shape[0] // factor, codes.shape[1] // factor
    out = np.empty((rows, cols), dtype=np.float32)
    band = 64
    for r in range(0, rows, band):
        n = min(band, rows - r)
        part = _RATE[codes[r * factor : (r + n) * factor, : cols * factor]]
        out[r : r + n] = part.reshape(n, factor, cols, factor).mean(axis=(1, 3))
    return np.log1p(out)


@dataclass(frozen=True)
class MotionField:
    """Le mouvement entre deux images d'une zone : l'aller et le retour, `(vers le sud, vers l'est)` en mètres du repère."""

    area: RadarArea
    cell_m: float
    forward: np.ndarray | None  # float32 (2, lignes, colonnes) ; None : aucun mouvement trouvé
    backward: np.ndarray | None

    @classmethod
    def between(cls, first: RadarFrame, last: RadarFrame) -> MotionField:
        area = first.area
        # Au moins 4 x 4 pixels : la grille nord-américaine (2,4 km au repère, ~1,7 km au sol) coûterait sinon six fois plus.
        factor = max(4, round(CELL_M / area.pixel_m))
        log0, log1 = _coarse_log(first, factor), _coarse_log(last, factor)
        cell = factor * area.pixel_m
        forward = dense_flow(log0, log1, min_wet=MIN_WET)
        backward = dense_flow(log1, log0, min_wet=MIN_WET) if forward is not None else None
        if forward is None or backward is None:
            return cls(area, cell, None, None)
        # Le mouvement est déjà lissé sur plusieurs mailles : une sur deux suffit, et tient dans quatre fois moins de mémoire.
        halves = [np.stack([_downsample2x(v) * np.float32(cell) for v in flow]) for flow in (forward, backward)]
        return cls(area, 2 * cell, halves[0], halves[1])

    def tile_shifts(self, lon: np.ndarray, lat: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None:
        """`shifts` aux 256 x 256 pixels d'une tuile, de longitudes `(1, 256)` et latitudes `(256, 1)`."""

        def nodes(values: np.ndarray) -> np.ndarray:
            flat = values.ravel()
            return np.append(flat[::_NODE_PX], 2 * flat[-1] - flat[-2])

        found = self.shifts(nodes(lon)[None, :], nodes(lat)[:, None])
        if found is None:
            return None
        (a, b), (c, d) = ((_SPREAD @ east @ _SPREAD.T, _SPREAD @ north @ _SPREAD.T) for east, north in found)
        return (a, b), (c, d)

    def shifts(self, lon: np.ndarray, lat: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None:
        """Aux points donnés, le mouvement aller puis retour en degrés `(longitude, latitude)`."""
        if self.forward is None or self.backward is None:
            return None
        px, py = self.area.project(lat, lon)
        step = 1e-3
        east = self.area.project(lat, lon + step)
        north = self.area.project(lat + step, lon)
        # Les mètres du repère par degré de longitude et de latitude : de quoi passer d'un déplacement à l'autre.
        a, c = (east[0] - px) / step, (east[1] - py) / step
        b, d = (north[0] - px) / step, (north[1] - py) / step
        det = a * d - b * c
        _, rows, cols = self.forward.shape
        col = np.clip(px / self.cell_m - 0.5, 0, cols - 1)
        row = np.clip((self.area.top_m - py) / self.cell_m - 0.5, 0, rows - 1)

        def degrees(flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dx = _bilinear_sample(flow[1], row, col)
            dy = -_bilinear_sample(flow[0], row, col)
            return (d * dx - b * dy) / det, (a * dy - c * dx) / det

        return degrees(self.forward), degrees(self.backward)

    def dump(self) -> bytes:
        out = io.BytesIO()
        if self.forward is None or self.backward is None:
            np.savez(out, cell_m=self.cell_m)
        else:
            np.savez_compressed(
                out, cell_m=self.cell_m, forward=self.forward.astype(np.float16), backward=self.backward.astype(np.float16)
            )
        return out.getvalue()

    @classmethod
    def read(cls, area: RadarArea, raw: bytes) -> MotionField:
        with np.load(io.BytesIO(raw), allow_pickle=False) as held:
            if "forward" not in held:
                return cls(area, float(held["cell_m"]), None, None)
            return cls(area, float(held["cell_m"]), held["forward"].astype(np.float32), held["backward"].astype(np.float32))


def _mix(first: SmoothSample, last: SmoothSample, alpha: float) -> SmoothSample:
    """Les deux images déplacées, mélangées en mm/h ; le bord adouci suit le même mélange."""
    if not first.codes.any() and not last.codes.any():
        return SmoothSample(first.codes, None, first.inside | last.inside)
    log_rate = np.log1p(((1.0 - alpha) * _RATE[first.codes] + alpha * _RATE[last.codes]) / 0.1)
    codes = np.searchsorted(CODE_LOG_LEVELS, log_rate, side="right").astype(np.uint8)
    edge = None
    if first.edge is not None or last.edge is not None:
        steps = [np.where(s.codes > 0, EDGE_FULL if s.edge is None else s.edge, 0).astype(np.float32) for s in (first, last)]
        edge = np.rint((1.0 - alpha) * steps[0] + alpha * steps[1]).astype(np.uint8)
    return SmoothSample(codes, edge, first.inside | last.inside)


def computed_tile_png(
    motion: MotionField, first: Sampler, last: Sampler, alpha: float, z: int, x: int, y: int, style: TileStyle = "classes"
) -> bytes:
    """La tuile (z, x, y) à la fraction `alpha` (entre 0 et 1) du chemin de la première image à la dernière."""
    lon, lat = _tile_lonlat_1d(z, x, y)
    shifts = motion.tile_shifts(lon, lat)
    if shifts is None:
        sample = _mix(first(lon, lat), last(lon, lat), alpha)
    else:
        (east0, north0), (east1, north1) = shifts
        sample = _mix(
            first(lon - alpha * east0, lat - alpha * north0),
            last(lon - (1.0 - alpha) * east1, lat - (1.0 - alpha) * north1),
            alpha,
        )
    if style == "classes" and sample.codes.any():
        return encode_png(CODE_TO_CLASS[sample.codes])
    return sample.png()


class MotionStore:
    """Les mouvements déjà cherchés : les derniers en mémoire, et sur disque pour l'autre processus de la passerelle."""

    def __init__(self, memory: int = 12) -> None:
        self._memory = memory
        self._held: OrderedDict[tuple[object, ...], MotionField] = OrderedDict()
        self._busy: dict[tuple[object, ...], threading.Lock] = {}
        self._lock = threading.Lock()

    def _get(self, key: tuple[object, ...]) -> MotionField | None:
        with self._lock:
            found = self._held.get(key)
            if found is not None:
                self._held.move_to_end(key)
            return found

    def fetch(
        self, key: tuple[object, ...], path: Path | None, area: RadarArea, load: Callable[[], tuple[RadarFrame, RadarFrame] | None]
    ) -> MotionField | None:
        """Le mouvement de cette paire, cherché une seule fois même si vingt tuiles le demandent ; None si une image manque."""
        found = self._get(key)
        if found is not None:
            return found
        with self._lock:
            busy = self._busy.setdefault(key, threading.Lock())
        try:
            with busy:
                found = self._get(key)
                if found is None:
                    found = self._read(path, area)
                if found is None:
                    frames = load()
                    if frames is None:
                        return None
                    found = MotionField.between(*frames)
                    self._write(path, found)
                with self._lock:
                    self._held[key] = found
                    while len(self._held) > self._memory:
                        self._held.popitem(last=False)
                return found
        finally:
            with self._lock:
                self._busy.pop(key, None)

    @staticmethod
    def _read(path: Path | None, area: RadarArea) -> MotionField | None:
        if path is None:
            return None
        try:
            return MotionField.read(area, path.read_bytes())
        except FileNotFoundError:
            return None
        except Exception as exc:  # un fichier abîmé : le mouvement est cherché de nouveau, le fichier réécrit
            log.warning("mouvement illisible %s : %s", path, exc)
            return None

    @staticmethod
    def _write(path: Path | None, motion: MotionField) -> None:
        if path is None:
            return
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(motion.dump())
            os.replace(tmp, path)
        except OSError as exc:
            log.debug("mouvement non gardé %s : %s", path, exc)
            with contextlib.suppress(OSError):
                tmp.unlink()


__all__ = ["CELL_M", "MAX_GAP_S", "STEP_S", "MotionField", "MotionStore", "computed_epochs", "computed_tile_png"]
