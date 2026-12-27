"""Mosaïques radar Météo-France (lame d'eau : métropole, Antilles, Réunion, Nouvelle-Calédonie) : téléchargement toutes les 5 minutes et images gardées.

L'API `DPRadar` ne rend que la dernière image (pas d'historique) : la passerelle la lit dès qu'une nouvelle est
publiée (la date de fin des 5 minutes de cumul, `validity_time`, se lit dans un petit document JSON avant le fichier de
2 Mo), la range sur disque en classes d'intensité (`app/radar_grid.py`) et garde les dernières heures pour l'animation.
Relevé le 18/11/2026 : l'image qui finit à 08 h 25 était publiée à 08 h 27.

Deux processus servent l'API : un verrou de fichier (`fcntl`, absent sous Windows) évite qu'ils téléchargent chacun.
Quota de l'API : 850 requêtes / 5 min (DPRadar) ; ici deux requêtes toutes les 5 minutes et par zone (un collecteur par zone,
chacun avec son dossier : `radar/` pour la métropole, `radar/<zone>/` pour les autres).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

import httpx
import numpy as np

from app.config import Settings, redact_secret
from app.radar_grid import METROPOLE, NODATA, RadarArea, RadarFrame, encode_acrr, read_hdf5
from app.radar_merge import COVERAGE_FILE, save_covered
from app.radar_nowcast import NowcastStore

try:  # pragma: no cover - dépend du système
    import fcntl
except ImportError:  # Windows : pas de verrou, un seul processus en développement
    fcntl = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

SOURCE_MODEL = "meteofrance-lame-d-eau"
ATTRIBUTION = "Source : Météo-France, mosaïque radar lame d'eau (Licence Ouverte 2.0)"
INTERVAL_S = 300
# Une image est publiée 2 à 3 minutes après sa fin : on ne la demande qu'une minute après le pas suivant.
FIRST_TRY_AFTER_S = INTERVAL_S + 60
RETRY_EVERY_S = 45
FRESH_WITHIN_S = 900

# Au début d'un fichier d'image (décompressé) : ses octets sont des codes de `app/radar_scale.py`, pas des classes.
CODES_MAGIC = b"codes-1\0"


class RadarStore:
    """Les images sur disque (une par fin de cumul, en codes d'intensité compressés) et les dernières en mémoire."""

    def __init__(self, directory: str | Path, keep_seconds: int, memory_frames: int = 2, area: RadarArea = METROPOLE) -> None:
        self.directory = Path(directory)
        self.area = area
        self.keep_seconds = keep_seconds
        self._memory: OrderedDict[int, tuple[int, int, RadarFrame]] = OrderedDict()
        self._valid: dict[int, tuple[int, int, bool]] = {}
        self._memory_frames = memory_frames
        self._lock = threading.Lock()

    def _path(self, epoch: int) -> Path:
        return self.directory / f"{epoch}.rz"

    def epochs(self) -> list[int]:
        """Les fins de cumul gardées sur disque, de la plus ancienne à la plus récente."""
        if not self.directory.is_dir():
            return []
        found = []
        for entry in self.directory.glob("*.rz"):
            with contextlib.suppress(ValueError):
                found.append(int(entry.stem))
        return sorted(found)

    def _stat_sig(self, epoch: int) -> tuple[int, int] | None:
        try:
            st = self._path(epoch).stat()
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def stamp(self, epoch: int) -> int | None:
        """Date d'écriture (ns) du fichier d'une image, ou None s'il n'existe plus : fait partie de la clé du cache des tuiles."""
        sig = self._stat_sig(epoch)
        return sig[0] if sig is not None else None

    def is_readable(self, epoch: int) -> bool:
        """Vrai si le fichier de cette image existe et se décode en une grille valide (vérifié une seule fois par signature disque)."""
        sig = self._stat_sig(epoch)
        if sig is None:
            return False
        with self._lock:
            cached_valid = self._valid.get(epoch)
            if cached_valid is not None and cached_valid[:2] == sig:
                return cached_valid[2]
        return self.load(epoch) is not None

    def save(self, frame: RadarFrame) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self._path(frame.epoch)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(zlib.compress(CODES_MAGIC + frame.codes.tobytes(), 1))
            os.replace(tmp, target)
            sig = self._stat_sig(frame.epoch)
            if sig is not None:
                with self._lock:
                    self._valid[frame.epoch] = (sig[0], sig[1], True)
                    if frame.epoch in self._memory:
                        self._memory[frame.epoch] = (sig[0], sig[1], frame)
                        self._memory.move_to_end(frame.epoch)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise

    def load(self, epoch: int) -> RadarFrame | None:
        sig = self._stat_sig(epoch)
        if sig is None:
            with self._lock:
                self._memory.pop(epoch, None)
                self._valid.pop(epoch, None)
            return None
        with self._lock:
            held = self._memory.get(epoch)
            if held is not None and held[:2] == sig:
                self._memory.move_to_end(epoch)
                return held[2]
            cached_valid = self._valid.get(epoch)
            if cached_valid is not None and cached_valid[:2] == sig and not cached_valid[2]:
                return None
        path = self._path(epoch)
        try:
            raw = zlib.decompress(path.read_bytes())
        except (FileNotFoundError, OSError, zlib.error):
            with self._lock:
                self._memory.pop(epoch, None)
                self._valid[epoch] = (sig[0], sig[1], False)
            return None
        pixels = self.area.rows * self.area.cols
        coded = raw.startswith(CODES_MAGIC) and len(raw) == len(CODES_MAGIC) + pixels
        if not coded and len(raw) != pixels:
            with self._lock:
                self._memory.pop(epoch, None)
                self._valid[epoch] = (sig[0], sig[1], False)
            return None
        end = datetime.fromtimestamp(epoch, tz=UTC)
        image = np.frombuffer(raw, dtype=np.uint8, offset=len(CODES_MAGIC) if coded else 0).reshape(self.area.rows, self.area.cols)
        if coded:
            frame = RadarFrame(end=end, codes=image, area=self.area)
        elif int(image.max()) <= 9:  # un fichier d'avant les codes : des classes 0..9, sans entête
            frame = RadarFrame(end=end, classes=image, area=self.area)
        else:
            with self._lock:
                self._memory.pop(epoch, None)
                self._valid[epoch] = (sig[0], sig[1], False)
            return None
        with self._lock:
            self._valid[epoch] = (sig[0], sig[1], True)
            existing = self._memory.get(epoch)
            if existing is not None and existing[:2] == sig:
                self._memory.move_to_end(epoch)
                return existing[2]
            self._memory[epoch] = (sig[0], sig[1], frame)
            while len(self._memory) > self._memory_frames:
                self._memory.popitem(last=False)
            return frame

    def purge(self, now: float) -> int:
        """Supprime les images plus vieilles que la durée gardée ; rend leur nombre. Les `.tmp` oubliés partent aussi."""
        removed = 0
        for epoch in self.epochs():
            if epoch < now - self.keep_seconds:
                # PermissionError : Windows ne supprime pas un fichier en cours de lecture, il part à la purge suivante
                with contextlib.suppress(FileNotFoundError, PermissionError):
                    self._path(epoch).unlink()
                    removed += 1
                with self._lock:
                    self._memory.pop(epoch, None)
                    self._valid.pop(epoch, None)
        if self.directory.is_dir():
            for stale in self.directory.glob("*.tmp"):
                with contextlib.suppress(OSError):
                    if stale.stat().st_mtime < now - 3600:
                        stale.unlink()
        return removed


def _acquire_exclusive(directory: Path) -> tuple[bool, IO[str] | None]:
    """Acquire a non-blocking cross-process file lock synchronously in a worker thread."""
    if fcntl is None:
        return True, None
    directory.mkdir(parents=True, exist_ok=True)
    handle = open(directory / ".lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return False, None
    return True, handle


def _release_exclusive(handle: IO[str]) -> None:
    """Unlock and close a cross-process file lock handle."""
    try:
        fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        handle.close()


@contextlib.asynccontextmanager
async def _aexclusive(directory: Path) -> AsyncIterator[bool]:
    """Async non-blocking cross-process file lock offloaded to a worker thread."""
    mine, handle = await asyncio.to_thread(_acquire_exclusive, directory)
    try:
        yield mine
    finally:
        if handle is not None:
            await asyncio.to_thread(_release_exclusive, handle)


def parse_validity(doc: object) -> int:
    """La fin de cumul (époque UTC) de l'image la plus récente, lue dans le document JSON de l'observation."""
    if not isinstance(doc, dict):
        raise ValueError("document d'observation illisible")
    for link in doc.get("links", []):
        stamp = link.get("validity_time") if isinstance(link, dict) else None
        if stamp:
            return int(datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp())
    raise ValueError("aucune date de validité dans le document d'observation")


class RadarCollector:
    """Lit la mosaïque quand une nouvelle image est publiée."""

    # Lus par les routes et la santé, comme ceux des radars hors de France (`app/collectors/radar_world.py`).
    source_model = SOURCE_MODEL
    attribution = ATTRIBUTION
    interval_s = INTERVAL_S

    def __init__(
        self,
        client: httpx.AsyncClient,
        store: RadarStore,
        settings: Settings,
        area: RadarArea = METROPOLE,
        nowcast: NowcastStore | None = None,
    ) -> None:
        self._client = client
        self.store = store
        self.area = area
        # Les îles dont la pluie est prolongée de 30 min (`app/radar_nowcast.py`) : leurs mm sont gardés à chaque image.
        self.nowcast = nowcast
        self.nowcast_error: str | None = None
        # L'adresse de la métropole est réglable (`METEOFRANCE_RADAR_URL`) ; les autres zones n'en changent que le nom de la zone.
        self._url = settings.radar_observation_url.replace(f"/mosaiques/{METROPOLE.dpradar}/", f"/mosaiques/{area.dpradar}/")
        self._settings = settings
        self.last_error: str | None = None
        self._last_try = 0.0
        # Serialize HDF5 decoding and pixel classification to bound memory usage.
        self._decode_lock = asyncio.Lock()
        # Appelé avec chaque image écrite par ce processus et la date de son fichier : pré-rendu des tuiles (`app/tile_store.py`).
        self.on_new_frame: Callable[[RadarFrame, int], None] | None = None

    @property
    def health_name(self) -> str:
        return "meteofrance-radar" if self.area is METROPOLE else f"meteofrance-radar-{self.area.slug}"

    def enabled(self) -> bool:
        key = self._settings.meteofrance_api_key
        return self._settings.radar_enabled and key is not None and bool(key.get_secret_value().strip())

    def due(self, now: float) -> bool:
        """Une image plus récente peut-elle exister ? (rien d'écrit, ou le pas suivant est publié)"""
        epochs = self.store.epochs()
        if now - self._last_try < RETRY_EVERY_S:
            return False
        return not epochs or now >= epochs[-1] + FIRST_TRY_AFTER_S

    async def refresh(self, now: float | None = None) -> bool:
        """Télécharge l'image si elle est plus récente que la dernière gardée. Vrai si une image a été écrite."""
        now = time.time() if now is None else now
        if not self.enabled() or not await asyncio.to_thread(self.due, now):
            return False
        self._last_try = now
        async with _aexclusive(self.store.directory) as mine:
            if not mine:
                return False
            try:
                return await self._fetch_new(now)
            except Exception as exc:  # une panne de la source ne doit jamais sortir de la tâche de fond
                self.last_error = redact_secret(f"{type(exc).__name__}: {exc}", self._settings)[:300]
                log.warning("radar %s : %s", self.area.slug, self.last_error)
                return False

    async def _fetch_new(self, now: float) -> bool:
        headers = {
            "apikey": self._settings.meteofrance_api_key.get_secret_value().strip(),  # type: ignore[union-attr]
            "accept": "*/*",
            "User-Agent": self._settings.user_agent,
        }
        timeout = self._settings.http_timeout_seconds
        doc = await self._client.get(self._url, headers=headers, timeout=timeout)
        doc.raise_for_status()
        newest = parse_validity(doc.json())
        epochs = await asyncio.to_thread(self.store.epochs)
        if epochs and newest <= epochs[-1]:
            return False  # pas encore de nouvelle image : on redemandera dans 45 s
        resp = await self._client.get(
            f"{self._url}/produit", params={"maille": 500}, headers=headers, timeout=60.0
        )
        resp.raise_for_status()
        async with self._decode_lock:
            end, data = await asyncio.to_thread(read_hdf5, resp.content, self.area)
            if epochs and int(end.timestamp()) <= epochs[-1]:
                # L'annonce avance avant le fichier : récrire l'image gardée changerait son adresse et ferait redessiner ses tuiles.
                log.info("radar %s : le fichier donne encore l'image de %s UTC, pas celle annoncée", self.area.slug, f"{end:%H:%M}")
                return False
            codes = await asyncio.to_thread(encode_acrr, data)
        frame = RadarFrame(end=end, codes=codes, area=self.area)
        if self.area is METROPOLE:
            # Où la lame d'eau a une mesure : la fusion avec OPERA (`app/radar_merge.py`) ne la croit que là, avant d'écrire l'image.
            await asyncio.to_thread(save_covered, self.store.directory / COVERAGE_FILE, data != NODATA)
        await asyncio.to_thread(self.store.save, frame)
        await asyncio.to_thread(self.store.purge, now)
        stamp = await asyncio.to_thread(self.store.stamp, frame.epoch)
        if self.on_new_frame is not None and stamp is not None:
            try:
                self.on_new_frame(frame, stamp)
            except Exception:  # le pré-rendu des tuiles ne doit jamais coûter l'image radar
                log.exception("radar %s : pré-rendu des tuiles non lancé", self.area.slug)
        if self.nowcast is not None:
            try:
                await asyncio.to_thread(self.nowcast.add, frame.epoch, data, now)
                self.nowcast_error = None
            except Exception as exc:  # la pluie prolongée ne doit jamais coûter l'image radar
                self.nowcast_error = f"{type(exc).__name__}: {exc}"[:300]
                log.warning("pluie prolongée %s : %s", self.area.slug, self.nowcast_error)
        self.last_error = None
        return True

    async def run_forever(self) -> None:
        """Tâche de fond : une vérification par minute, un téléchargement seulement quand une image est due."""
        while True:
            try:
                await self.refresh()
            except Exception as exc:  # disque plein ou illisible avant la lecture : la tâche de fond doit survivre et réessayer
                self.last_error = redact_secret(str(exc) or type(exc).__name__, self._settings)[:300]
                log.warning("radar %s : vérification interrompue : %s", self.area.slug, self.last_error)
            await asyncio.sleep(60)
