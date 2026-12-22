"""Pluie de la demi-heure aux Antilles : la mosaïque radar ANTILLES prolongée 30 min par le mouvement des averses.

Méthode du banc du 28/11/2026 (lot 5b du plan « voyage » de Vigie, scripts hors dépôt), variante « un vecteur par île » :

- chaque nouvelle image garde ses mm (`ACRR`, 0,01 mm en 5 min, pixels de 500 m) dans une fenêtre autour des îles
  (`NowcastStore`), à côté de ses classes d'intensité (`app/radar_grid.py` ne garde que les classes) ;
- le mouvement des averses de chaque île est mesuré entre l'image de t et celles de t-15 et t-30 min : corrélation croisée
  par FFT sur un carré de 256 km autour de l'île, champ réduit à 1 km (log de l'intensité), en deux passes (la seconde
  décale l'image ancienne du premier résultat : sans elle, la fenêtre de Hann tirait la vitesse vers zéro, essai synthétique
  du banc), puis moyenné avec celui du run d'avant ;
- la pluie d'un point à t + L est lue dans l'image de t en remontant la trajectoire (x - v L), moyenne de 3 x 3 pixels.

Bilan provisoire du banc (11 h le 28/11/2026, 142 cas de pluie aux communes, « pluie » = 0,5 mm/h au moins) : de 0 à 30 min,
détection 44 %, fausses alertes 56 %, CSI 0,28, contre 0,14 pour la persistance et 0,01 pour AROME-OM horaire ; de 30 à
60 min, CSI 0,05 : rien n'est annoncé après 30 min (choix d'Axel du 28/11/2026). Sous 0,5 mm/h, le pas est dit sec, car le
score a été mesuré à ce seuil. Aucune requête de plus à Météo-France : seules les images déjà téléchargées servent.

Points servis : la Martinique et l'archipel de la Guadeloupe (la grille du banc, à 5 km près) ; ailleurs, rien.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import threading
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.radar_grid import ANTILLES, NODATA, PIXEL_M, UNDETECT, RadarArea
from app.radar_optflow import advect_field, dense_flow
from app.radar_optflow import interpolate_1min as morph_interpolate_1min

SOURCE_MODEL = "vigie-radar-extrapolation"
ATTRIBUTION = (
    "Source : Météo-France, mosaïque radar lame d'eau (Licence Ouverte 2.0), prolongée de 30 min par Vigie "
    "(mouvement des averses mesuré sur les 30 dernières minutes)"
)
STEP_S = 300
STEPS = 6  # 6 pas de 5 min : 30 min
MIN_MM_H = 0.5  # en dessous, le pas est dit sec (seuil du banc)
FRESH_WITHIN_S = 900  # une image plus vieille ne sert plus à prévoir
KEEP_S = 45 * 60  # les images en mm gardées : t-30 min (± 5) et une marge

HALF_WINDOW_KM = 160  # la fenêtre en mm : 160 km autour du centre de chaque île (le carré du mouvement fait 256 km)
SQUARE_KM = 256
# forecast_dense: largest gap (px of 1 km a minute; 0.3 = 18 km/h) between its wet-mean vector and the rigid one, or half
# the rigid speed when that is more.
DENSE_AGREE_PX_MIN = 0.3
# Growing blur (`NowcastStore.blur`, off by default): standard deviation (km) of the weights around the traced point, one value
# a step. Where the showers will be is less and less certain, so the rain is averaged over a wider and wider disc.
BLUR_KM = (1.0, 1.6, 2.2, 2.8, 3.4, 4.0)
MARGIN_DEG = 0.05  # les points servis : la boîte de l'île du banc, élargie de 5 km

WET_LOG = math.log10(0.5 / 0.1)  # 0,5 mm/h dans le champ du mouvement


@dataclass(frozen=True)
class Island:
    """Une île (ou un archipel) : la boîte de ses points (sud, nord, ouest, est) et le centre de son carré de mouvement."""

    name: str
    box: tuple[float, float, float, float]
    centre: tuple[float, float]

    def contains(self, lat: float, lon: float) -> bool:
        south, north, west, east = self.box
        return south - MARGIN_DEG <= lat <= north + MARGIN_DEG and west - MARGIN_DEG <= lon <= east + MARGIN_DEG


# Les boîtes de la grille du banc (pas de 0,025°) : Martinique ; Guadeloupe, Marie-Galante, les Saintes et la Désirade.
ISLANDS: dict[str, tuple[Island, ...]] = {
    ANTILLES.slug: (
        Island("martinique", (14.375, 14.9, -61.25, -60.8), (14.65, -61.02)),
        Island("guadeloupe", (15.825, 16.525, -61.825, -60.975), (16.2, -61.4)),
    ),
}


def pixel(area: RadarArea, lat: float, lon: float) -> tuple[float, float]:
    """(ligne, colonne) continues dans la grille de 500 m de la zone (le pixel i couvre [i, i + 1))."""
    x, y = area.project(lat, lon)
    return (area.top_m - float(y)) / PIXEL_M, float(x) / PIXEL_M


def window_of(area: RadarArea, islands: tuple[Island, ...]) -> tuple[int, int, int, int]:
    """La fenêtre gardée en mm (ligne 0, ligne 1, colonne 0, colonne 1), de côtés pairs, bornée à la grille."""
    half = HALF_WINDOW_KM * 1000.0 / PIXEL_M
    rows, cols = [], []
    for island in islands:
        r, c = pixel(area, *island.centre)
        rows += [r - half, r + half]
        cols += [c - half, c + half]
    # Début sur un indice pair : le champ à 1 km regroupe les mêmes 2 x 2 pixels que sur l'image entière (comme au banc).
    r0, c0 = max(0, int(min(rows))), max(0, int(min(cols)))
    r0, c0 = r0 - r0 % 2, c0 - c0 % 2
    r1, c1 = min(area.rows, int(max(rows)) + 1), min(area.cols, int(max(cols)) + 1)
    r1 -= (r1 - r0) % 2
    c1 -= (c1 - c0) % 2
    return r0, r1, c0, c1


# ------------------------------------------------------------------------------------------------ mouvement


def field_1km(window: np.ndarray) -> np.ndarray:
    """Le champ du calcul de mouvement : 1 km (moyenne 2 x 2), log10(R / 0,1 mm/h) borné à 0 ; hors couverture = sec."""
    v = window.astype(np.float32)
    v[window >= UNDETECT] = 0.0
    h, w = window.shape
    r = v.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)) * 0.12  # 0,01 mm en 5 min -> mm/h
    return np.log10(np.maximum(r, 0.1) / 0.1).astype(np.float32)


def _hann(n: int) -> np.ndarray:
    w = np.hanning(n).astype(np.float32)
    return np.outer(w, w)


def shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    """Le déplacement (lignes, colonnes) tel que b(x) ≈ a(x - d), la corrélation normalisée au pic et la part mouillée
    minimale des deux carrés (côté n)."""
    n = a.shape[-1]
    w = _hann(n)
    wet = min(float((a > WET_LOG).mean()), float((b > WET_LOG).mean()))
    a = (a - a.mean()) * w
    b = (b - b.mean()) * w
    c = np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b), s=(n, n))
    i, j = np.unravel_index(int(c.argmax()), c.shape)
    c0 = c[i, j]

    def parabola(m1: float, p1: float) -> float:
        d = m1 - 2 * c0 + p1
        return float(np.clip(0.5 * (m1 - p1) / d, -0.5, 0.5)) if d < 0 else 0.0

    di = parabola(c[(i - 1) % n, j], c[(i + 1) % n, j])
    dj = parabola(c[i, (j - 1) % n], c[i, (j + 1) % n])
    dl = (i - n if i > n // 2 else i) + di
    dc = (j - n if j > n // 2 else j) + dj
    norm = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float(dl), float(dc), float(c0 / norm) if norm > 0 else 0.0, wet


def island_vector(ref: np.ndarray, old: np.ndarray, centre: tuple[int, int], minutes: float) -> tuple[np.ndarray | None, float]:
    """Le vecteur d'une île (px de 1 km par minute, lignes puis colonnes) entre `old` et `ref` (champs à 1 km), mesuré sur un
    carré de `SQUARE_KM` autour de `centre` ; None si la mesure n'est pas sûre. Rend aussi la corrélation."""
    n = SQUARE_KM
    h = n // 2
    l0 = int(np.clip(centre[0] - h, 0, ref.shape[0] - n))
    c0 = int(np.clip(centre[1] - h, 0, ref.shape[1] - n))
    dec_l = dec_c = 0
    total = (0.0, 0.0)
    corr = wet = 0.0
    for _ in range(2):
        al = int(np.clip(l0 - dec_l, 0, ref.shape[0] - n))
        ac = int(np.clip(c0 - dec_c, 0, ref.shape[1] - n))
        dl, dc, corr, wet = shift(old[al : al + n, ac : ac + n], ref[l0 : l0 + n, c0 : c0 + n])
        total = (dl + (l0 - al), dc + (c0 - ac))
        dec_l, dec_c = round(total[0]), round(total[1])
    if wet >= 0.003 and corr >= 0.2 and math.hypot(*total) < 0.4 * n:
        return np.array(total) / minutes, corr
    return None, corr


def pairs(t: int, epochs: set[int]) -> list[tuple[int, float]]:
    """Les images les plus proches de t - 15 min et de t - 30 min (à 5 min près) : [(époque, écart en minutes)]."""
    found: list[tuple[int, float]] = []
    for target in (15, 30):
        for gap in (0, -5, 5):
            e = t - (target + gap) * 60
            if e in epochs and all(e != p[0] for p in found):
                found.append((e, (t - e) / 60.0))
                break
    return found


def measure(t: int, fields: dict[int, np.ndarray], centres: dict[str, tuple[int, int]], previous: dict | None) -> dict:
    """Le mouvement de chaque île à l'époque t (`fields` : époque -> champ à 1 km), avec la mémoire du run d'avant :
    `{île: {"vec": [lignes, colonnes] en px de 1 km par minute, "t": époque de la mesure, "state": measured|kept|none}}`.
    Comme au banc : une mesure se moyenne avec la précédente de moins de 15 min ; sans mesure, la précédente reste 30 min."""
    ref = fields[t]
    found = pairs(t, set(fields))
    out: dict = {}
    for name, centre in centres.items():
        measures = [island_vector(ref, fields[e], centre, m) for e, m in found]
        good = [(vec, q) for vec, q in measures if vec is not None]
        before = (previous or {}).get(name)
        was_measured = before is not None and before.get("state") in ("measured", "kept")
        if good:
            vec = sum(q * v for v, q in good) / sum(q for _, q in good)
            if was_measured and t - int(before["t"]) <= 900:
                vec = 0.5 * vec + 0.5 * np.asarray(before["vec"])
            out[name] = {"vec": [float(vec[0]), float(vec[1])], "t": t, "state": "measured"}
        elif was_measured and t - int(before["t"]) <= 1800:
            out[name] = {"vec": list(before["vec"]), "t": int(before["t"]), "state": "kept"}
        else:
            out[name] = {"vec": [0.0, 0.0], "t": t, "state": "none"}
    return out


def speed_and_origin(vec: list[float]) -> tuple[float, float | None]:
    """(km/h, direction d'où viennent les averses en degrés) d'un vecteur en px de 1 km par minute (une ligne de plus = vers le sud)."""
    north, east = -vec[0] * 60.0, vec[1] * 60.0
    speed = math.hypot(north, east)
    if speed < 0.5:
        return round(speed, 1), None
    return round(speed, 1), round((math.degrees(math.atan2(-east, -north)) + 360.0) % 360.0, 0)


# ------------------------------------------------------------------------------------------------ images gardées


@dataclass
class PointForecast:
    island: str
    radar_epoch: int
    rates_mm_h: list[float | None]  # STEPS valeurs : (t, t + 5 min], (t + 5, t + 10]…
    state: str
    vec: list[float]


class OutsideError(ValueError):
    """Le point n'est sur aucune île servie."""


class NowcastStore:
    """Les fenêtres en mm des dernières images d'une zone et le mouvement mesuré à chacune (un dossier `nowcast/` à part).

    Écrit par le processus qui télécharge (sous le verrou du collecteur), lu par les deux processus de la passerelle : tout
    passe par le disque (écriture atomique), rien n'est gardé d'un run à l'autre en mémoire."""

    def __init__(self, directory: str | Path, area: RadarArea = ANTILLES, blur: bool = False) -> None:
        self.directory = Path(directory)
        self.blur = blur
        self.area = area
        self.islands = ISLANDS[area.slug]
        self.window = window_of(area, self.islands)
        r0, _, c0, _ = self.window
        self.centres_1km: dict[str, tuple[int, int]] = {}
        for island in self.islands:
            r, c = pixel(area, *island.centre)
            self.centres_1km[island.name] = (int((r - r0) / 2), int((c - c0) / 2))
        self._cache: tuple[int, int, np.ndarray] | None = None  # (époque, date du fichier, fenêtre) de la dernière lue
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()

    @property
    def shape(self) -> tuple[int, int]:
        r0, r1, c0, c1 = self.window
        return r1 - r0, c1 - c0

    def _mm(self, epoch: int) -> Path:
        return self.directory / f"{epoch}.mm"

    def _motion(self, epoch: int) -> Path:
        return self.directory / f"{epoch}.motion.json"

    def epochs(self) -> list[int]:
        """Les images gardées en mm, de la plus ancienne à la plus récente."""
        if not self.directory.is_dir():
            return []
        found = []
        for entry in self.directory.glob("*.mm"):
            with contextlib.suppress(ValueError):
                found.append(int(entry.stem))
        return sorted(found)

    def load(self, epoch: int) -> np.ndarray | None:
        path = self._mm(epoch)
        try:
            stamp = path.stat().st_mtime_ns
            with self._lock:
                if self._cache is not None and self._cache[:2] == (epoch, stamp):
                    return self._cache[2]
            raw = zlib.decompress(path.read_bytes())
        except (OSError, zlib.error):
            return None
        h, w = self.shape
        if len(raw) != h * w * 2:
            return None
        window = np.frombuffer(raw, dtype=np.uint16).reshape(h, w)
        with self._lock:
            self._cache = (epoch, stamp, window)
        return window

    def motion(self, epoch: int) -> dict | None:
        try:
            return json.loads(self._motion(epoch).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    @staticmethod
    def _write(target: Path, payload: bytes) -> None:
        tmp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(payload)
            os.replace(tmp, target)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise

    def add(self, epoch: int, data: np.ndarray, now: float) -> dict:
        """Une nouvelle image entière de la zone : garde sa fenêtre en mm, mesure le mouvement, purge ; rend le mouvement."""
        r0, r1, c0, c1 = self.window
        window = np.ascontiguousarray(data[r0:r1, c0:c1], dtype=np.uint16)
        with self._io_lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._write(self._mm(epoch), zlib.compress(window.tobytes(), 1))
            fields = {epoch: field_1km(window)}
            for e, _ in pairs(epoch, set(self.epochs())):
                old = self.load(e)
                if old is not None:
                    fields[e] = field_1km(old)
            before = [e for e in self.epochs() if e < epoch]
            previous = self.motion(before[-1]) if before else None
            moved = measure(epoch, fields, self.centres_1km, previous)
            self._write(self._motion(epoch), json.dumps(moved).encode("utf-8"))
            self._purge_unlocked(now)
            return moved

    def _purge_unlocked(self, now: float) -> int:
        removed = 0
        for epoch in self.epochs():
            if epoch < now - KEEP_S:
                for path in (self._mm(epoch), self._motion(epoch)):
                    with contextlib.suppress(FileNotFoundError):
                        path.unlink()
                with self._lock:
                    if self._cache is not None and self._cache[0] == epoch:
                        self._cache = None
                removed += 1
        if self.directory.is_dir():
            for stale in self.directory.glob("*.tmp"):
                with contextlib.suppress(OSError):
                    if stale.stat().st_mtime < now - 3600:
                        stale.unlink()
        return removed

    def purge(self, now: float) -> int:
        with self._io_lock:
            return self._purge_unlocked(now)

    def latest(self, now: float) -> int | None:
        """La dernière image qui a sa fenêtre et son mouvement, si elle a moins de `FRESH_WITHIN_S`."""
        for epoch in reversed(self.epochs()):
            if self._motion(epoch).exists():
                return epoch if now - epoch <= FRESH_WITHIN_S else None
        return None

    def island_of(self, lat: float, lon: float) -> Island:
        for island in self.islands:
            if island.contains(lat, lon):
                return island
        raise OutsideError(", ".join(i.name for i in self.islands))

    def forecast(self, lat: float, lon: float, now: float) -> PointForecast | None:
        """La pluie des 30 prochaines minutes au point (mm/h par pas de 5 min, 0 sous `MIN_MM_H`, None hors couverture) ;
        None sans image récente. `OutsideError` hors des îles servies."""
        island = self.island_of(lat, lon)
        epoch = self.latest(now)
        if epoch is None:
            return None
        window, moved = self.load(epoch), self.motion(epoch)
        if window is None or moved is None or island.name not in moved:
            return None
        r0, _, c0, _ = self.window
        r, c = pixel(self.area, lat, lon)
        r, c = r - r0, c - c0
        vec = moved[island.name]["vec"]
        vr, vc = 2.0 * vec[0], 2.0 * vec[1]  # px de 500 m par minute
        rates: list[float | None] = []
        for k in range(STEPS):
            r, c = r - vr * 5.0, c - vc * 5.0  # trajectoire remontée : la pluie de t + L vient de x - v L
            rates.append(mean_blurred(window, r, c, BLUR_KM[k]) if self.blur else mean_3x3(window, r, c))
        return PointForecast(island.name, epoch, rates, moved[island.name]["state"], list(vec))

    def interpolate_1min(
        self, epoch0: int, epoch1: int, steps: int = 5
    ) -> list[tuple[int, np.ndarray, str]] | None:
        """Interpolate intermediate 1 km rain-rate frames (mm/h) between `epoch0` and `epoch1`.

        Uses bidirectional pyramidal optical flow (`app.radar_optflow.interpolate_1min`) with
        automatic fallback to linear blending when wet coverage is too low or flow is unavailable.
        Returns `None` if `epoch1 <= epoch0`, `steps <= 1`, or either window cannot be loaded.
        """
        if epoch1 <= epoch0 or steps <= 1:
            return None
        w0, w1 = self.load(epoch0), self.load(epoch1)
        if w0 is None or w1 is None:
            return None
        mm0, valid0 = acrr_1km_mm_h(w0)
        mm1, valid1 = acrr_1km_mm_h(w1)
        frames = morph_interpolate_1min(mm0, mm1, steps=steps, valid0=valid0, valid1=valid1)
        span = epoch1 - epoch0
        return [(epoch0 + round(k * span / steps), frame, method) for k, (frame, method) in enumerate(frames, 1)]

    def forecast_dense(self, lat: float, lon: float, now: float) -> PointForecast | None:
        """Experimental 30-minute point nowcast via dense optical flow on 1 km fields, with automatic
        fallback to the calibrated 2-pass FFT rigid forecast (`self.forecast`).

        Uses consecutive 5-minute frames `(latest - STEP_S, latest)` inside the island's `SQUARE_KM`
        window; if the previous frame is missing or optical flow cannot be estimated safely, falls
        back seamlessly to `self.forecast(lat, lon, now)`.

        The dense flow only refines a motion the calibrated rigid measure also sees: without a rigid vector measured
        now (state `measured`, correlation >= 0.2), or with a wet-mean dense vector more than `DENSE_AGREE_PX_MIN`
        (or half the rigid speed) away from it, the rigid forecast is returned. A dense flow fits any two frames, even
        unrelated ones (it then moved rain ~15 px a step), so its own residual cannot judge it.
        """
        island = self.island_of(lat, lon)
        epoch = self.latest(now)
        if epoch is None:
            return None
        rigid = self.forecast(lat, lon, now)
        if rigid is None or rigid.state != "measured":
            return rigid
        w_cur = self.load(epoch)
        w_prev = self.load(epoch - STEP_S)
        if w_cur is None or w_prev is None:
            return rigid
        mm_prev, valid_prev = acrr_1km_mm_h(w_prev)
        mm_cur, valid_cur = acrr_1km_mm_h(w_cur)
        n = SQUARE_KM
        half = n // 2
        cy, cx = self.centres_1km[island.name]
        y0 = int(np.clip(cy - half, 0, mm_cur.shape[0] - n))
        x0 = int(np.clip(cx - half, 0, mm_cur.shape[1] - n))
        patch_prev = mm_prev[y0 : y0 + n, x0 : x0 + n]
        patch_cur = mm_cur[y0 : y0 + n, x0 : x0 + n]
        v_prev = valid_prev[y0 : y0 + n, x0 : x0 + n]
        v_cur = valid_cur[y0 : y0 + n, x0 : x0 + n]
        if float(v_cur.mean()) < 0.5 or float(v_prev.mean()) < 0.5:
            return rigid
        flow = dense_flow(np.log1p(patch_prev), np.log1p(patch_cur), wet_threshold=math.log1p(MIN_MM_H))
        if flow is None:
            return rigid
        vy, vx = flow
        wet_mask = patch_cur >= MIN_MM_H
        mean_vy = float(vy[wet_mask].mean() if wet_mask.any() else vy.mean()) / 5.0
        mean_vx = float(vx[wet_mask].mean() if wet_mask.any() else vx.mean()) / 5.0
        gap = math.hypot(mean_vy - rigid.vec[0], mean_vx - rigid.vec[1])
        if gap > max(DENSE_AGREE_PX_MIN, 0.5 * math.hypot(rigid.vec[0], rigid.vec[1])):
            return rigid
        r0, _, c0, _ = self.window
        r_500, c_500 = pixel(self.area, lat, lon)
        ry = int(np.clip(round((r_500 - r0) / 2.0) - y0, 0, n - 1))
        cx_p = int(np.clip(round((c_500 - c0) / 2.0) - x0, 0, n - 1))
        rates: list[float | None] = []
        for step in range(1, STEPS + 1):
            adv_mm = advect_field(patch_cur, vy, vx, float(step), valid_mask=v_cur)
            adv_valid = advect_field(v_cur.astype(np.float32), vy, vx, float(step)) >= 0.5
            y_lo, y_hi = max(0, ry - 1), min(n, ry + 2)
            x_lo, x_hi = max(0, cx_p - 1), min(n, cx_p + 2)
            blk_val = adv_mm[y_lo:y_hi, x_lo:x_hi]
            blk_ok = adv_valid[y_lo:y_hi, x_lo:x_hi]
            if int(blk_ok.sum()) < max(1, blk_ok.size // 2):
                rates.append(None)
            else:
                rate = float(blk_val[blk_ok].mean())
                rates.append(round(rate, 2) if rate >= MIN_MM_H else 0.0)
        return PointForecast(island.name, epoch, rates, "optflow_dense", [mean_vy, mean_vx])


def acrr_to_mm_h(window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw `ACRR` (`uint16` in 0.01 mm / 5 min) into `(mm_h_float32, valid_mask)`."""
    valid = window != NODATA
    clean = np.where(window >= UNDETECT, 0, window).astype(np.float32) * 0.12
    return clean, valid


def acrr_1km_mm_h(window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Downsample a 500 m `ACRR` window by 2x2 into `(1 km mm/h, valid_mask)`."""
    mm_h, valid = acrr_to_mm_h(window)
    h, w = (mm_h.shape[0] // 2) * 2, (mm_h.shape[1] // 2) * 2
    mm_1km = mm_h[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)).astype(np.float32)
    valid_1km = valid[:h, :w].reshape(h // 2, 2, w // 2, 2).all(axis=(1, 3))
    return mm_1km, valid_1km


def mean_blurred(window: np.ndarray, r: float, c: float, sigma_km: float) -> float | None:
    """The rain rate (mm/h) around (r, c), averaged with Gaussian weights of `sigma_km` cut at 3 standard deviations, 0 under
    `MIN_MM_H`. The rules of `mean_3x3` for the rest: None out of the window, or with less than half of the weight covered."""
    i, j = math.floor(r), math.floor(c)
    if i < 0 or j < 0 or i >= window.shape[0] or j >= window.shape[1]:
        return None
    sigma = sigma_km * 1000.0 / PIXEL_M
    n = math.ceil(3 * sigma)
    top, left = max(0, i - n), max(0, j - n)
    block = window[top : i + n + 1, left : j + n + 1]
    rows = np.arange(top, top + block.shape[0]) + 0.5 - r
    cols = np.arange(left, left + block.shape[1]) + 0.5 - c
    weights = np.exp(-(rows[:, None] ** 2 + cols[None, :] ** 2) / (2 * sigma**2))
    valid = block != NODATA
    covered = float(weights[valid].sum())
    if covered < 0.5 * 2 * math.pi * sigma**2:  # half of the whole disc: what is out of the window is not covered either
        return None
    values = np.where(block >= UNDETECT, 0, block).astype(np.float64)
    mm_h = float((values * weights)[valid].sum()) / covered * 0.12
    return round(mm_h, 2) if mm_h >= MIN_MM_H else 0.0


def mean_3x3(window: np.ndarray, r: float, c: float) -> float | None:
    """L'intensité (mm/h) moyenne des 3 x 3 pixels autour de (r, c), 0 sous `MIN_MM_H` ; None si moins de la moitié est couverte
    par les radars ou si le point sort de la fenêtre."""
    i, j = math.floor(r), math.floor(c)
    if i - 1 < 0 or j - 1 < 0 or i + 2 > window.shape[0] or j + 2 > window.shape[1]:
        return None
    block = window[i - 1 : i + 2, j - 1 : j + 2]
    valid = block != NODATA
    if int(valid.sum()) < 5:
        return None
    values = np.where(block >= UNDETECT, 0, block).astype(np.float64)
    mm_h = float(values[valid].sum() / valid.sum()) * 0.12
    return round(mm_h, 2) if mm_h >= MIN_MM_H else 0.0
