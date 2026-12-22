"""L'échelle d'intensité des tuiles de pluie (radar et PIAF) : les neuf classes de la légende, et une échelle fine sur un octet.

Une image radar est gardée en **codes** (un octet par pixel, comme les classes d'avant) : 0 = rien à dessiner (sec, sous 0,1 mm/h
ou hors couverture), puis 240 paliers logarithmiques de 0,1 mm/h à plus de 64 mm/h. Chaque seuil de la légende est exactement le
début d'un palier : la classe d'un pixel se relit donc sans erreur depuis son code (`CODE_TO_CLASS`).

Deux rendus partent des mêmes codes :

- `classes` (par défaut) : une couleur par classe, comme toujours. vigie-api relit ces couleurs-là pour « il pleut maintenant » :
  ce rendu ne doit pas changer sans elle ;
- `smooth` (`?style=smooth`) : les couleurs sont interpolées entre les seuils, pour les cartes. À la valeur d'un seuil, la couleur et
  l'opacité sont celles de la légende. Il ne colore pas un pixel de plus que `classes` ; aux zooms interpolés, l'opacité
  descend sur le bord de la pluie, à l'intérieur de la zone mouillée.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

TileStyle = Literal["classes", "smooth"]

# Seuils des classes d'intensité (mm/h) : en dessous du premier, ou hors couverture, rien n'est dessiné.
THRESHOLDS_MM_H = (0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
# Une couleur (R, V, B, A) par classe 1..9 ; la classe 0 est transparente.
PALETTE = (
    (0, 0, 0, 0),
    (166, 206, 227, 170),
    (96, 165, 250, 200),
    (37, 99, 235, 215),
    (34, 197, 94, 225),
    (250, 204, 21, 235),
    (249, 115, 22, 240),
    (220, 38, 38, 245),
    (162, 28, 175, 250),
    (88, 28, 135, 255),
)

# Paliers de chaque classe 1..9 : un palier vaut 3 % d'écart. Au-delà de 64 mm/h la couleur ne change plus, les paliers ne
# servent qu'à l'interpolation.
_STEPS = (48, 24, 24, 24, 24, 24, 24, 24, 24)
_ENDS = (*THRESHOLDS_MM_H[1:], 2 * THRESHOLDS_MM_H[-1])


def _levels() -> np.ndarray:
    parts = [low * (high / low) ** (np.arange(n) / n) for low, high, n in zip(THRESHOLDS_MM_H, _ENDS, _STEPS, strict=True)]
    return np.concatenate(parts)


# Le début (mm/h) des paliers 1..240, et la classe de chaque code 0..240.
CODE_LEVELS_MM_H = _levels()
CODES = len(CODE_LEVELS_MM_H) + 1
CODE_TO_CLASS = np.concatenate([[0], np.repeat(np.arange(1, 10), _STEPS)]).astype(np.uint8)
# Le premier code de chaque classe 0..9.
CLASS_START = np.concatenate([[0], 1 + np.cumsum((0, *_STEPS[:-1]))]).astype(np.uint8)


def _log(mm_h: np.ndarray) -> np.ndarray:
    """L'échelle de l'interpolation, log1p(mm/h / 0,1) : la pluie varie plutôt en rapport qu'en écart."""
    return np.log1p(np.asarray(mm_h, dtype=np.float32) * np.float32(10.0))


# Une intensité représentative (mm/h) par classe 0..9, et son logarithme, pour l'interpolation du rendu en classes.
CLASS_TO_MM_H = np.array([0.0, 0.25, 0.72, 1.45, 2.85, 5.70, 11.3, 22.6, 45.2, 80.0], dtype=np.float32)
CLASS_TO_LOG = _log(CLASS_TO_MM_H)
LOG_THRESHOLDS = _log(np.asarray(THRESHOLDS_MM_H, dtype=np.float32))
# Le milieu (géométrique) de chaque palier, pour l'interpolation du rendu continu.
_NEXT = np.append(CODE_LEVELS_MM_H[1:], _ENDS[-1])
CODE_TO_LOG = np.concatenate([[np.float32(0.0)], _log(np.sqrt(CODE_LEVELS_MM_H * _NEXT))]).astype(np.float32)
CODE_LOG_LEVELS = _log(CODE_LEVELS_MM_H)
# Le code qui porte l'intensité représentative d'une classe : une image connue seulement en classes (fichier d'avant).
CLASS_TO_CODE = np.searchsorted(CODE_LEVELS_MM_H, CLASS_TO_MM_H, side="right").astype(np.uint8)


def codes_from_mm_h(mm_h: np.ndarray) -> np.ndarray:
    """Le code de chaque intensité en mm/h (0 sous le premier seuil). Les valeurs invalides sont à écarter avant."""
    return np.searchsorted(CODE_LEVELS_MM_H.astype(np.float32), mm_h, side="right").astype(np.uint8)


# ------------------------------------------------------------------------------------------------ rendu continu

# Bord de la pluie : l'opacité monte en quatre paliers à l'intérieur de la zone mouillée, puis reste celle de la légende.
EDGE_ALPHA = (0.35, 0.55, 0.72, 0.87)
EDGE_FULL = len(EDGE_ALPHA)
# Où l'opacité redevient entière, en part du chemin entre le bord de la zone et le centre d'une maille de pluie faible.
_EDGE_SHARE = 0.6
_EDGE_SCALE = np.float32(EDGE_FULL / (_EDGE_SHARE * float(CLASS_TO_LOG[1] - LOG_THRESHOLDS[0])))
# Codes regroupés sous une même couleur : 8 couleurs dans la première classe, 6 dans les suivantes, 2 sur le bord. Deux fois plus
# de couleurs ne se voyaient pas et alourdissaient les tuiles d'un quart (mesuré le 22/12/2026).
_GROUP = (6, *(4,) * 7, 24)
_EDGE_GROUP = 24


def edge_of(class_log: np.ndarray) -> np.ndarray:
    """Le palier d'opacité (0 au bord, `EDGE_FULL` à l'intérieur) d'après la valeur interpolée des classes."""
    return np.clip((class_log - LOG_THRESHOLDS[0]) * _EDGE_SCALE, 0, EDGE_FULL).astype(np.uint8)


def _smooth_palette() -> tuple[tuple[tuple[int, int, int, int], ...], np.ndarray]:
    """La palette du rendu continu et sa table `[palier de bord, code]` -> numéro de couleur."""
    colours = [PALETTE[0]]
    index = np.zeros((EDGE_FULL + 1, CODES), dtype=np.uint8)

    def colour(cls: int, share: float) -> np.ndarray:
        low = np.asarray(PALETTE[cls], dtype=np.float64)
        return low + share * (np.asarray(PALETTE[min(cls + 1, 9)], dtype=np.float64) - low)

    for cls, (steps, group) in enumerate(zip(_STEPS, _GROUP, strict=True), start=1):
        start = int(CLASS_START[cls])
        for at in range(0, steps, group):
            index[:, start + at : start + at + group] = len(colours)
            colours.append(tuple(int(v) for v in np.rint(colour(cls, at / steps))))
    for edge, factor in enumerate(EDGE_ALPHA):  # le bord n'est adouci que dans la pluie faible (première classe)
        for at in range(0, _STEPS[0], _EDGE_GROUP):
            index[edge, 1 + at : 1 + at + _EDGE_GROUP] = len(colours)
            red, green, blue, alpha = colour(1, at / _STEPS[0])
            colours.append((round(red), round(green), round(blue), round(alpha * factor)))
    return tuple(colours), index


SMOOTH_PALETTE, SMOOTH_INDEX = _smooth_palette()
