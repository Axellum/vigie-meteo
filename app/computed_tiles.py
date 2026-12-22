"""La file des tuiles calculées entre deux images radar (`app/radar_motion.py`).

Une animation demande d'un coup les tuiles de toutes ses images, dans le désordre. Dessinées ainsi, chaque tuile relisait deux ou
quatre images de 12 à 19 millions de pixels et les réduisait : ~260 ms de processeur par tuile en Europe, pour ~20 ms de dessin.
Ici un seul fil par processus, de priorité basse comme celui du pré-rendu, prend une paire d'images à la fois : il la lit une fois et
dessine à la suite toutes les tuiles qui l'attendent. Les autres routes gardent leurs fils, et une seule paire est en mémoire.

Une tuile qui a attendu plus longtemps que le délai de celui qui la demande n'est pas dessinée : sous la charge, la file rattrape
son retard au lieu de travailler pour des clients déjà partis.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from app.tile_store import _lower_priority

# Le délai d'une tuile dans Vigie (`TILE_TIMEOUT_S` de son collecteur radar).
MAX_WAIT_S = 8.0


class TooLate(Exception):
    """La tuile a attendu trop longtemps : celui qui la demandait a abandonné."""


@dataclass
class _Tile:
    draw: Callable[[Any], bytes | None]
    asked: float
    done: Future[bytes | None] = field(default_factory=Future)


@dataclass
class _Batch:
    load: Callable[[], Any]
    tiles: list[_Tile] = field(default_factory=list)


class PairQueue:
    """Les tuiles qui attendent, rangées par paire d'images ; les paires sont servies dans l'ordre d'arrivée."""

    def __init__(self, max_wait_s: float = MAX_WAIT_S, clock: Callable[[], float] = time.monotonic) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="computed", initializer=_lower_priority)
        self._waiting: OrderedDict[Hashable, _Batch] = OrderedDict()
        self._lock = threading.Lock()
        self._max_wait_s = max_wait_s
        self._clock = clock

    def submit(self, pair: Hashable, load: Callable[[], Any], draw: Callable[[Any], bytes | None]) -> Future[bytes | None]:
        """Une tuile de cette paire : `draw` reçoit ce que `load` a lu, une fois pour toutes celles qui attendent ensemble.

        Le résultat est None si `load` rend None (une image purgée) ; `TooLate` si la tuile a trop attendu."""
        tile = _Tile(draw, self._clock())
        with self._lock:
            batch = self._waiting.get(pair)
            if batch is None:
                # Une tuile qui arrive pendant le dessin de sa paire repart à la fin de la file : aucune paire n'attend les autres sans fin.
                self._executor.submit(self._next)
                batch = self._waiting[pair] = _Batch(load)
            batch.tiles.append(tile)
        return tile.done

    def _next(self) -> None:
        with self._lock:
            _, batch = self._waiting.popitem(last=False)
        held: Any = None
        loaded = False
        for tile in batch.tiles:
            if not tile.done.set_running_or_notify_cancel():
                continue
            try:
                if self._late(tile):
                    raise TooLate
                if not loaded:
                    held, loaded = batch.load(), True
                    if self._late(tile):  # la lecture a pu attendre un calcul de mouvement
                        raise TooLate
                tile.done.set_result(tile.draw(held) if held is not None else None)
            except Exception as exc:  # rendue à celui qui attend cette tuile ; les suivantes sont dessinées
                tile.done.set_exception(exc)

    def _late(self, tile: _Tile) -> bool:
        return self._clock() - tile.asked > self._max_wait_s

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        with self._lock:
            waiting = [tile for batch in self._waiting.values() for tile in batch.tiles]
            self._waiting.clear()
        for tile in waiting:
            tile.done.cancel()


__all__ = ["MAX_WAIT_S", "PairQueue", "TooLate"]
