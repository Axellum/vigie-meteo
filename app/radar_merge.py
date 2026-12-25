"""Mosaïque radar d'Europe fusionnée : la lame d'eau de Météo-France là où elle voit, OPERA partout ailleurs.

**Pourquoi.** Les deux mosaïques décrivent les mêmes averses mais pas avec les mêmes zones ni les mêmes couleurs, et la carte ne
dessinait qu'une mosaïque à la fois, choisie par le centre de la vue : à 9,8° E (le bord de la mosaïque France) elle passait de
l'une à l'autre, et l'Italie n'avait aucun radar tant que le centre restait à l'ouest. La passerelle sert maintenant, sous le nom
`europe`, une seule carte dont chaque point vient toujours de la même source, quelle que soit la vue :

- là où la mosaïque de Météo-France a une mesure **et la mesure bien** (son masque de couverture, relevé à chaque image, à 25 km
  au moins du bord de ce qu'elle mesure), ses classes, à 500 m ;
- ailleurs, celles d'OPERA, abaissées d'une classe (`OPERA_SHIFT`) ;
- entre les deux, sur ~10 km, un mélange des deux, pour qu'une averse ne soit pas coupée net.

**Pourquoi pas jusqu'au bord de la lame d'eau.** Mesuré le 18/12/2026 (07 h 25 UTC), selon la part des points couverts dans les
61 km alentour : dans la bande de 0 à ~30 km avant le bord de la couverture, la lame d'eau ne mouille que 2 à 8 % des points là où
OPERA (abaissé) en mouille 12 à 16 % (IoU des zones mouillées 0,14 à 0,36) ; plus à l'intérieur, 20,2 % contre 19,1 % et un IoU de
0,68. Le bord de la couverture (hors portée des radars, relief, mer) est la limite de la mesure, pas de la pluie.

**Le recalage d'OPERA.** Le composite OPERA est la réflectivité *maximale de la colonne* (`app/radar_world.py`), pas la pluie qui
touche le sol, et il dépasse la lame d'eau d'environ une classe. Mesuré le 18/12/2026 sur 4 instants (07 h 10 à 07 h 25 UTC),
sur 1,38 million de points communs (la couverture de la mosaïque France, ouest 8° W à est 12° E, 40° N à 53° N) :
OPERA brut dépasse la lame d'eau de 1,02 classe en moyenne là où les deux pleuvent, mouille 20,6 % des points contre 16,8 %, et
n'a la même classe que dans 80,5 % des cas ; abaissé d'une classe (la classe 1 devient sèche), il en mouille 16,6 %, a la même
classe dans 85,5 % des cas et à une classe près dans 95,8 %. Un appariement des répartitions image par image donne
`[0, 1, 1, 2, 3, 4, 5, 6, 8, 9]` aux 4 instants, soit presque le même décalage, mais garde les 20 % de points mouillés d'OPERA :
un décalage fixe est plus simple, ne change pas d'une image à l'autre (pas de scintillement) et rend la même étendue de pluie. Le
décalage vient d'un seul temps de situation (décembre, pluie de front) : à revoir sur un orage d'été.

**Sans mesure de couverture** (la première image France n'est pas encore lue) la tuile reste celle d'OPERA, brute, comme avant.
Sans image France à cette date, OPERA abaissé partout.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.radar_grid import (
    METROPOLE,
    TRANSPARENT_TILE,
    Points,
    RadarFrame,
    SmoothSample,
    _tile_lonlat_1d,
    encode_png,
    sample_both,
    sample_classes,
)
from app.radar_scale import CLASS_START, CODES, EDGE_FULL, TileStyle

# Les classes d'OPERA sont abaissées de tant (la classe 1 devient 0 : sèche). Voir l'en-tête.
OPERA_SHIFT = 1
# La couverture est gardée à 1 km (2 x 2 pixels de la lame d'eau) ; le mélange s'étend sur cette largeur de fenêtre, en pixels de 1 km.
COVERAGE_CELL_M = 1000.0
FEATHER_CELLS = 61
# Le poids de la lame d'eau monte de 0 à 1 quand la part des points couverts dans la fenêtre passe de FEATHER_FROM à FEATHER_TO
# (un bord droit : à ~21 km puis ~30 km à l'intérieur de la couverture).
FEATHER_FROM = 0.85
FEATHER_TO = 0.98
# Une image France à plus de cet écart (secondes) de l'image d'Europe n'est pas celle du même instant.
MAX_EPOCH_GAP_S = 150

COVERAGE_FILE = "coverage.cov"
# Le dossier des choix de `MergedEurope._france_for`, à côté des images d'Europe : un petit fichier par image. En mémoire, les derniers.
CHOICES_DIR = "france-choice"
MAX_CHOICES = 200


def shift_opera(classes: np.ndarray) -> np.ndarray:
    """Les classes d'OPERA abaissées de `OPERA_SHIFT` (0 reste 0, la classe 1 devient 0)."""
    out = classes.astype(np.int16) - OPERA_SHIFT
    out[(classes == 0) | (out < 0)] = 0
    return out.astype(np.uint8)


def _shifted_codes() -> np.ndarray:
    """`shift_opera` sur l'échelle fine : chaque code descend d'une classe en gardant sa place dans celle-ci."""
    starts = [int(v) for v in CLASS_START] + [CODES]
    table = np.zeros(CODES, dtype=np.uint8)
    for cls in range(OPERA_SHIFT + 1, 10):
        low, high = starts[cls], starts[cls + 1]
        to_low, to_high = starts[cls - OPERA_SHIFT], starts[cls - OPERA_SHIFT + 1]
        table[low:high] = to_low + np.arange(high - low) * (to_high - to_low) // (high - low)
    return table


_SHIFTED_CODES = _shifted_codes()
# Le bord adouci d'OPERA abaissé : sa classe 1 est devenue sèche, le bord est donc celui de la classe d'au-dessus. L'opacité
# monte sur les premiers codes au-dessus du seuil (de 0,1 à 0,15 mm/h).
_SHIFTED_EDGE = np.minimum(np.maximum(np.arange(CODES) - 1, 0) // 3, EDGE_FULL).astype(np.uint8)


def _window_sum(a: np.ndarray, size: int, axis: int) -> np.ndarray:
    """La somme glissante sur `size` cases le long d'un axe, hors grille = 0 (entiers : exacte)."""
    pad = size // 2
    widths = [(pad, size - 1 - pad) if i == axis else (0, 0) for i in range(a.ndim)]
    padded = np.pad(a, widths, mode="constant")
    zero_shape = list(padded.shape)
    zero_shape[axis] = 1
    c = np.concatenate([np.zeros(zero_shape, dtype=np.int32), np.cumsum(padded, axis=axis, dtype=np.int32)], axis=axis)
    n = padded.shape[axis]
    upper = np.take(c, np.arange(size, n + 1), axis=axis)
    lower = np.take(c, np.arange(0, n - size + 1), axis=axis)
    return upper - lower


@dataclass(frozen=True)
class FranceCoverage:
    """Où la lame d'eau a une mesure (hors `nodata`), à 1 km, et le poids de ses classes dans le mélange (0 à 255)."""

    covered: np.ndarray  # bool (rows, cols) à 1 km
    weight: np.ndarray  # uint8 (rows, cols) à 1 km

    @classmethod
    def from_mask(cls, mask: np.ndarray) -> FranceCoverage:
        """À partir du masque à 500 m (vrai = mesuré) : un point de 1 km est couvert si ses quatre pixels le sont."""
        rows, cols = (mask.shape[0] // 2) * 2, (mask.shape[1] // 2) * 2
        coarse = mask[:rows, :cols].reshape(rows // 2, 2, cols // 2, 2).all(axis=(1, 3))
        total = _window_sum(_window_sum(coarse.astype(np.int32), FEATHER_CELLS, 0), FEATHER_CELLS, 1)
        share = total / float(FEATHER_CELLS * FEATHER_CELLS)
        weight = np.rint(255.0 * np.clip((share - FEATHER_FROM) / (FEATHER_TO - FEATHER_FROM), 0.0, 1.0)).astype(np.uint8)
        return cls(covered=coarse, weight=weight)

    def sample(self, points: Points) -> tuple[np.ndarray, np.ndarray]:
        """(poids de 0 à 1, couvert) aux points donnés ; 0 et faux hors de la grille de la lame d'eau."""
        px, py = points.on(METROPOLE)
        col = np.floor(px / COVERAGE_CELL_M).astype(np.int64)
        row = np.floor((METROPOLE.top_m - py) / COVERAGE_CELL_M).astype(np.int64)
        inside = (col >= 0) & (col < self.weight.shape[1]) & (row >= 0) & (row < self.weight.shape[0])
        weight = np.zeros(px.shape, dtype=np.float32)
        covered = np.zeros(px.shape, dtype=bool)
        weight[inside] = self.weight[row[inside], col[inside]] / 255.0
        covered[inside] = self.covered[row[inside], col[inside]]
        return weight, covered


def merged_classes(
    europe: RadarFrame | None, france: RadarFrame | None, coverage: FranceCoverage | None, z: int, x: int, y: int
) -> tuple[np.ndarray, bool]:
    """Les classes de la tuile fusionnée (256 x 256) et si la tuile touche une des grilles."""
    return _classes_at(europe, france, coverage, z, *_tile_lonlat_1d(z, x, y))


def _classes_at(
    europe: RadarFrame | None,
    france: RadarFrame | None,
    coverage: FranceCoverage | None,
    z: int,
    lon_grid: np.ndarray,
    lat_grid: np.ndarray,
) -> tuple[np.ndarray, bool]:
    if europe is None:
        if france is None:
            return np.zeros((256, 256), dtype=np.uint8), False
        mesure, in_france = sample_classes(france, z, lon_grid, lat_grid)
        return mesure, bool(in_france.any())
    opera, inside = sample_classes(europe, z, lon_grid, lat_grid)
    if coverage is None:
        return opera, bool(inside.any())  # sans couverture connue : OPERA brut, comme avant la fusion
    opera = shift_opera(opera)
    if france is None:
        return opera, bool(inside.any())
    weight, covered = coverage.sample(Points(lon_grid, lat_grid))
    if not weight.any():
        return opera, bool(inside.any())
    mesure, in_france = sample_classes(france, z, lon_grid, lat_grid)
    # Là où la lame d'eau n'a pas de mesure, sa « classe » est celle d'OPERA : le mélange du bord n'y trouve que de la pluie OPERA.
    return _blend(weight, covered & in_france, mesure, opera), bool(inside.any() or in_france.any())


def _blend(weight: np.ndarray, use: np.ndarray, mesure: np.ndarray, opera: np.ndarray) -> np.ndarray:
    """La lame d'eau à hauteur de son poids, OPERA pour le reste et partout hors de `use`."""
    source = np.where(use, mesure, opera).astype(np.float32)
    return np.rint(weight * source + (1.0 - weight) * opera.astype(np.float32)).astype(np.uint8)


def merged_smooth(
    europe: RadarFrame | None, france: RadarFrame | None, coverage: FranceCoverage | None, z: int, x: int, y: int
) -> SmoothSample:
    """La tuile fusionnée du rendu continu : le même mélange que `merged_classes`, sur les codes, et les mêmes pixels mouillés."""
    return smooth_at(europe, france, coverage, z, Points(*_tile_lonlat_1d(z, x, y)))


def smooth_at(
    europe: RadarFrame | None, france: RadarFrame | None, coverage: FranceCoverage | None, z: int, points: Points
) -> SmoothSample:
    """`merged_smooth` aux points donnés (une grille de pixels d'écran, décalée ou non). Chaque image n'est lue qu'une fois : les
    classes, qui décident des pixels mouillés comme dans `_classes_at`, et les codes viennent de la même lecture."""
    single = france if europe is None else europe
    if single is None:
        return SmoothSample(np.zeros((256, 256), dtype=np.uint8), None, np.zeros((256, 256), dtype=bool))
    if europe is None or coverage is None:
        return sample_both(single, z, points)[1]
    classes, opera = sample_both(europe, z, points)
    classes = shift_opera(classes)
    codes = _SHIFTED_CODES[opera.codes]
    edge = None if opera.edge is None else _SHIFTED_EDGE[codes]
    inside = opera.inside
    if france is not None:
        weight, covered = coverage.sample(points)
        if weight.any():
            measured, mesure = sample_both(france, z, points)
            use = covered & mesure.inside
            classes = _blend(weight, use, measured, classes)
            codes = _blend(weight, use, mesure.codes, codes)
            edge = _merged_edge(np.where(use, weight, 0.0), mesure.edge, edge)
            inside = inside | mesure.inside
    wet = classes > 0
    if not wet.any():
        return SmoothSample(np.zeros_like(classes), None, wet)
    return SmoothSample(np.where(wet, np.maximum(codes, 1), 0).astype(np.uint8), edge, inside)


def _merged_edge(weight: np.ndarray, mesure: np.ndarray | None, opera: np.ndarray | None) -> np.ndarray | None:
    """Le bord de la source qui pèse le plus ; une source réduite à ce zoom n'a pas de bord adouci."""
    if mesure is None and opera is None:
        return None
    full = np.uint8(EDGE_FULL)
    return np.where(weight >= 0.5, full if mesure is None else mesure, full if opera is None else opera)


def merged_tile_png(
    europe: RadarFrame | None,
    france: RadarFrame | None,
    coverage: FranceCoverage | None,
    z: int,
    x: int,
    y: int,
    style: TileStyle = "classes",
) -> bytes:
    """La tuile (z, x, y) de la mosaïque d'Europe fusionnée : PNG de 256 px, transparent où il ne pleut pas."""
    if style == "smooth":
        return merged_smooth(europe, france, coverage, z, x, y).png()
    image, touches = merged_classes(europe, france, coverage, z, x, y)
    if not touches or not image.any():
        return TRANSPARENT_TILE
    return encode_png(image)


def combined_stamp(*parts: Any) -> int:
    """Un nombre qui change dès qu'une des valeurs données change : la clé du cache des tuiles fusionnées."""
    digest = hashlib.sha1("-".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:7], "big")


@dataclass(frozen=True)
class MergedFrame:
    """Snapshot atomique d'une image `europe` décodée : lie la complétude et la clé de cache au PNG réellement rendu."""

    epoch: int
    complete: bool
    stamp: int
    europe: RadarFrame | None
    france: RadarFrame | None
    coverage: FranceCoverage | None

    def tile(self, z: int, x: int, y: int, style: TileStyle = "classes") -> bytes:
        return merged_tile_png(self.europe, self.france, self.coverage, z, x, y, style)

    def sample(self, z: int, points: Points) -> SmoothSample:
        """L'image fusionnée aux points donnés, dans le rendu continu."""
        return smooth_at(self.europe, self.france, self.coverage, z, points)


class MergedEurope:
    """Ce que sert la zone `europe` : les images d'OPERA, fusionnées avec la lame d'eau de la même date.

    Se tient comme un collecteur pour les routes et le pré-rendu (`store`, `area`, `source_model`...), mais ne télécharge rien : les
    deux collecteurs qu'il lit (`europe` pour OPERA, `france` pour la métropole) gardent leurs images dans leurs dossiers.
    Une image d'Europe n'est annoncée que lorsque sa lame d'eau est là (elle arrive 2 min après sa fin, OPERA 4) ou, si la
    métropole ne publie plus, après `WAIT_FRANCE_S` : l'adresse d'une tuile ne change plus jamais, elle ne doit pas être donnée
    avant d'être complète. Passé ce délai le choix (avec quelle lame d'eau, ou sans) est fait une fois pour toutes, pour les deux
    processus (`_france_for`) : une lame d'eau arrivée après n'entre plus dans une image déjà servie sans elle."""

    WAIT_FRANCE_S = 600
    FRANCE_FALLBACK_SECONDS = 3600

    def __init__(self, europe: Any, france: Any, now: Callable[[], float] = time.time) -> None:
        self.europe = europe  # des collecteurs : `.store` est lu, rien n'est écrit
        self.france = france
        self._now = now
        self._coverage_cache: tuple[int, FranceCoverage] | None = None
        self._choices: dict[int, int | None] = {}
        self._lock = threading.RLock()
        # Lus par les routes comme ceux d'un collecteur. `source_model` reste celui d'OPERA : l'API le vérifie.
        self.area = europe.area
        self.source_model = europe.source_model
        self.attribution = europe.attribution + " ; " + france.attribution
        self.interval_s = europe.interval_s
        self.store = self

    # ------------------------------------------------------------------------------------------- les images

    def _readable_epochs(self, store: Any) -> list[int]:
        checker = getattr(store, "is_readable", None)
        if checker is not None:
            return [e for e in store.epochs() if checker(e)]
        return [e for e in store.epochs() if store.load(e) is not None]

    def _france_epoch(self, epoch: int, candidates: list[int] | None = None) -> int | None:
        pool = self._readable_epochs(self.france.store) if candidates is None else candidates
        near = min(pool, key=lambda e: abs(e - epoch), default=None)
        return near if near is not None and abs(near - epoch) <= MAX_EPOCH_GAP_S else None

    def _europe_epoch(self, epoch: int, candidates: list[int] | None = None) -> int | None:
        pool = self._readable_epochs(self.europe.store) if candidates is None else candidates
        near = min(pool, key=lambda e: abs(e - epoch), default=None)
        return near if near is not None and abs(near - epoch) <= MAX_EPOCH_GAP_S else None

    def _france_for(self, epoch: int) -> int | None:
        """La lame d'eau de l'image complète d'Europe `epoch` ; None : OPERA seul. Ne change plus une fois `WAIT_FRANCE_S` passé."""
        # L'heure est prise avant de regarder les images : une lame d'eau écrite dans le délai est toujours vue par qui décide après.
        now = self._now()
        if epoch in self._choices:
            return self._choices[epoch]
        found = self._france_epoch(epoch)
        if now - epoch <= self.WAIT_FRANCE_S:
            return found
        # Un disque qui refuse ne coûte pas l'image : le choix ne vaut alors que pour ce processus.
        with contextlib.suppress(OSError, ValueError):
            found = self._shared_choice(epoch, found)
        self._choices[epoch] = found
        for old in sorted(self._choices)[:-MAX_CHOICES]:
            del self._choices[old]
        return found

    def _shared_choice(self, epoch: int, found: int | None) -> int | None:
        """Le choix écrit par le premier des processus à servir cette image : `found` si c'est celui-ci, le sien sinon."""
        folder = Path(self.europe.store.directory) / CHOICES_DIR
        path = folder / str(epoch)
        if not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            kept = set(self.europe.store.epochs()) | {epoch}
            for old in folder.iterdir():  # les choix des images qui ne sont plus gardées
                if old.name.isdigit() and int(old.name) not in kept:
                    old.unlink(missing_ok=True)
            tmp = folder / f"{epoch}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                tmp.write_text("" if found is None else str(found), encoding="ascii")
                with contextlib.suppress(FileExistsError):
                    os.link(tmp, path)  # échoue si l'autre processus a déjà choisi, et n'apparaît qu'écrit en entier
            finally:
                tmp.unlink(missing_ok=True)
        text = path.read_text(encoding="ascii")
        return int(text) if text else None

    def is_complete(self, epoch: int) -> bool:
        """Vrai quand l'image OPERA de cette date est présente et décodable ; faux si servie provisoirement avec la France seule."""
        with self._lock:
            ee = self._europe_epoch(epoch)
            return ee is not None and self.europe.store.load(ee) is not None

    def frames_status(self) -> list[tuple[int, bool]]:
        """Les `(epoch, complete)` prêts à être servis, du plus ancien au plus récent, vérifiés décodables sous verrou."""
        with self._lock:
            now = self._now()
            opera_epochs = self._readable_epochs(self.europe.store)
            france_epochs = self._readable_epochs(self.france.store)
            status_by_epoch: dict[int, bool] = {}
            for e in opera_epochs:
                if now - e > self.WAIT_FRANCE_S or self._france_epoch(e, france_epochs) is not None:
                    status_by_epoch[e] = True
            if opera_epochs:
                newest_opera = opera_epochs[-1]
                for f in france_epochs:
                    if f > newest_opera + MAX_EPOCH_GAP_S:
                        status_by_epoch.setdefault(f, False)
            else:
                keep_s = int(getattr(self.europe.store, "keep_seconds", self.FRANCE_FALLBACK_SECONDS))
                for f in france_epochs:
                    if now - f <= keep_s:
                        status_by_epoch.setdefault(f, False)
            return sorted(status_by_epoch.items())

    def epochs(self) -> list[int]:
        """Les images d'Europe prêtes à être servies, de la plus ancienne à la plus récente.

        Une image de la métropole plus récente que la dernière image OPERA est exposée tout de suite (provisoire),
        puis complétée quand OPERA arrive (~2 min plus tard) : cela évite d'afficher la pluie avec 5 min de retard.
        """
        return [epoch for epoch, _ in self.frames_status()]

    def coverage(self) -> FranceCoverage | None:
        """La couverture de la dernière image de la métropole ; None tant qu'elle n'est pas écrite (OPERA seul, comme avant)."""
        path = Path(self.france.store.directory) / COVERAGE_FILE
        try:
            stamp = path.stat().st_mtime_ns
        except OSError:
            return None
        with self._lock:
            if self._coverage_cache is not None and self._coverage_cache[0] == stamp:
                return self._coverage_cache[1]
        try:
            coverage = FranceCoverage.from_mask(load_covered(path))
        except (OSError, zlib.error, ValueError):
            return None
        with self._lock:
            self._coverage_cache = (stamp, coverage)
        return coverage

    def _snapshot(self, epoch: int, *, require_listed: bool, want_complete: int | None = None) -> MergedFrame | None:
        with self._lock:
            if require_listed:
                listed = dict(self.frames_status())
                if epoch not in listed:
                    return None
            ee = self._europe_epoch(epoch)
            europe_frame = self.europe.store.load(ee) if ee is not None else None
            europe_stamp = self.europe.store.stamp(ee) if europe_frame is not None and ee is not None else None

            as_complete = want_complete == 1 or (want_complete is None and europe_frame is not None)
            fe = self._france_for(epoch) if as_complete and europe_frame is not None else self._france_epoch(epoch)
            france_frame = self.france.store.load(fe) if fe is not None else None
            france_stamp = self.france.store.stamp(fe) if france_frame is not None and fe is not None else None
            france_key = fe if france_frame is not None else None

            cov = self.coverage()
            has_cov = cov is not None

            if want_complete == 1:
                if europe_frame is None:
                    return None
                st = combined_stamp(1, europe_stamp, france_key, france_stamp, has_cov)
                return MergedFrame(
                    epoch=epoch,
                    complete=True,
                    stamp=st,
                    europe=europe_frame,
                    france=france_frame if has_cov else None,
                    coverage=cov,
                )
            if want_complete == 0:
                if france_frame is None:
                    return None
                st = combined_stamp(0, None, france_key, france_stamp, has_cov)
                return MergedFrame(
                    epoch=epoch,
                    complete=False,
                    stamp=st,
                    europe=None,
                    france=france_frame,
                    coverage=cov,
                )

            if europe_frame is None and france_frame is None:
                return None
            complete = europe_frame is not None
            st = combined_stamp(
                int(complete),
                europe_stamp if complete else None,
                france_key,
                france_stamp,
                has_cov,
            )
            return MergedFrame(
                epoch=epoch,
                complete=complete,
                stamp=st,
                europe=europe_frame,
                france=france_frame if (has_cov or not complete) else None,
                coverage=cov,
            )

    def resolve_served(self, epoch: int, want_complete: int | None = None) -> MergedFrame | None:
        """Snapshot atomique d'une image actuellement listée par `epochs()` (None sinon : 404 sur la route HTTP)."""
        return self._snapshot(epoch, require_listed=True, want_complete=want_complete)

    def complete_stamp(self, epoch: int) -> int | None:
        """La clé de cache de l'image complète (celle de `resolve_served(epoch, 1)`) sans décoder les images : pour lire une tuile déjà
        sur disque. L'appelant sait que l'image est listée ; None si OPERA n'a rien à cette date."""
        with self._lock:
            ee = self._europe_epoch(epoch)
            europe_stamp = self.europe.store.stamp(ee) if ee is not None else None
            if europe_stamp is None:
                return None
            fe = self._france_for(epoch)
            france_stamp = self.france.store.stamp(fe) if fe is not None else None
            return combined_stamp(1, europe_stamp, fe if france_stamp is not None else None, france_stamp, self.coverage() is not None)

    def stamp(self, epoch: int) -> int | None:
        """La clé de cache des tuiles de cette image, ou None si aucune des deux sources ne l'a en état décodable."""
        snap = self._snapshot(epoch, require_listed=False, want_complete=None)
        return snap.stamp if snap is not None else None

    def load(self, epoch: int) -> RadarFrame | None:
        snap = self._snapshot(epoch, require_listed=False, want_complete=None)
        if snap is None:
            return None
        return snap.europe if snap.europe is not None else snap.france

    def tile(self, epoch: int, z: int, x: int, y: int) -> bytes | None:
        """La tuile fusionnée de cette image (provisoire France seule si OPERA n'est pas encore là) ; None si aucune source ne l'a."""
        snap = self._snapshot(epoch, require_listed=False, want_complete=None)
        return snap.tile(z, x, y) if snap is not None else None


def save_covered(path: Path, covered: np.ndarray) -> None:
    """Écrit le masque de couverture (vrai = mesuré, à 500 m) de la dernière image de la métropole, de façon atomique."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = covered.shape
    payload = rows.to_bytes(4, "big") + cols.to_bytes(4, "big") + np.packbits(covered, axis=1).tobytes()
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(zlib.compress(payload, 6))
    os.replace(tmp, path)


def load_covered(path: Path) -> np.ndarray:
    """Le masque écrit par `save_covered`. `ValueError` si le fichier n'a pas la forme de la grille de la métropole."""
    raw = zlib.decompress(path.read_bytes())
    rows, cols = int.from_bytes(raw[:4], "big"), int.from_bytes(raw[4:8], "big")
    if (rows, cols) != (METROPOLE.rows, METROPOLE.cols):
        raise ValueError("masque de couverture inattendu")
    bits = np.frombuffer(raw[8:], dtype=np.uint8).reshape(rows, -1)
    return np.unpackbits(bits, axis=1, count=cols).astype(bool)


__all__ = [
    "COVERAGE_FILE",
    "OPERA_SHIFT",
    "FranceCoverage",
    "MergedEurope",
    "MergedFrame",
    "combined_stamp",
    "load_covered",
    "merged_classes",
    "merged_tile_png",
    "save_covered",
    "shift_opera",
    "smooth_at",
]
