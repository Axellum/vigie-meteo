"""Mesure ce que coûte une image radar hors de France : lecture, place sur disque, pré-rendu des tuiles (zooms 3 à 7).

Lit des fichiers déjà téléchargés, rien sur le réseau :

    python tools/measure_radar_world.py --opera OPERA@...@DBZH.h5 --geomet geomet.png --france lame_d_eau.h5

`--geomet` : une image GetMap de la grille nord-américaine (`app/radar_world.py`, `NA_BBOX_3857`, 5 477 x 3 394) ;
`--france` : un fichier `LAME_D_EAU` de la métropole, pour comparer à ce que la machine de production met déjà (146 tuiles en
1,19 s sur Oracle le 30/11/2026).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
import tracemalloc
import zlib
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.radar_grid import RadarFrame, decode_hdf5, tile_png  # noqa: E402
from app.radar_world import decode_geomet, decode_opera  # noqa: E402
from app.tile_store import TileStore  # noqa: E402


def measure(name: str, read: callable) -> None:  # type: ignore[valid-type]
    tracemalloc.start()
    started = time.perf_counter()
    frame: RadarFrame = read()
    seconds = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    stored = len(zlib.compress(frame.codes.tobytes(), 1))
    wet = float((frame.codes > 0).mean())
    with tempfile.TemporaryDirectory() as tmp:
        store = TileStore(tmp, prerender_max_zoom=7)
        base = Path(tmp) / "frame"
        started = time.perf_counter()
        stats = store.prerender(base, [(base, lambda z, x, y: tile_png(frame, z, x, y, "smooth"))], frame.area.bounds)
        assert stats is not None
        draw = time.perf_counter() - started
    print(
        f"{name}: lecture {seconds:.2f} s, pic de mémoire {peak / 1e6:.0f} Mo, image gardée {stored / 1e3:.0f} Ko "
        f"({frame.codes.nbytes / 1e6:.1f} Mo en mémoire), pluie sur {wet:.1%} de la grille ; pré-rendu {stats.tiles} tuiles "
        f"({stats.empty} vides) en {draw:.2f} s, {stats.png_bytes / 1e3:.0f} Ko"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--opera", type=Path)
    parser.add_argument("--geomet", type=Path)
    parser.add_argument("--france", type=Path)
    args = parser.parse_args()
    if args.france:
        measure("France (Météo-France)", lambda: decode_hdf5(args.france.read_bytes()))
    if args.opera:
        measure("Europe (OPERA)", lambda: decode_opera(args.opera.read_bytes()))
    if args.geomet:
        measure("Amérique du Nord (GeoMet)", lambda: decode_geomet(args.geomet.read_bytes(), datetime.now(UTC)))


if __name__ == "__main__":
    main()
