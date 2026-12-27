"""Radar hors de France : le composite européen OPERA et la mosaïque nord-américaine d'ECCC, lus dès qu'une image est publiée.

Même travail que `app/collectors/radar.py` pour Météo-France (une image gardée sur disque en classes d'intensité, les dernières
en mémoire, les tuiles pré-rendues), avec deux sources sans clé :

- **OPERA** (EUMETNET, CC BY 4.0) par l'API Open Radar Data de MeteoGate, en anonyme : une requête rend les liens des derniers
  composites `DBZH`, puis le fichier (2,2 Mo) est lu là où l'API l'indique. Le 30/11/2026 l'API répondait 200 requêtes par heure
  en anonyme (`X-RateLimit-Limit`, chiffre écrit nulle part) et ses liens menaient au stockage de secours d'EUMETNET (le principal
  était vide après une panne de son hébergeur) : on suit donc les liens de l'API, jamais une adresse de stockage écrite ici. Image
  publiée ~4,2 min après sa fin (médiane de 115 fichiers du 30/11) ; ici une à deux requêtes à l'API toutes les 5 minutes.
- **GeoMet** (ECCC) : les capacités WMS de la couche donnent la date de la dernière image (pas de 6 min), puis une image entière
  de la grille (`app/radar_world.py`) est demandée à cette date : deux requêtes toutes les 6 minutes.

Deux processus servent l'API : le verrou de fichier de `app/collectors/radar.py` fait télécharger l'un des deux.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import httpx

from app.collectors.radar import RadarStore, _aexclusive
from app.config import Settings
from app.radar_grid import RadarArea, RadarFrame
from app.radar_world import (
    EUROPE,
    GEOMET_LAYER,
    GEOMET_STYLE,
    NA_BBOX_3857,
    NA_COLS,
    NA_ROWS,
    NORTH_AMERICA,
    decode_geomet,
    decode_opera,
)

log = logging.getLogger(__name__)

RETRY_EVERY_S = 45
MAX_FILE_BYTES = 20_000_000  # un composite fait 2,2 Mo, une image GeoMet de la grille quelques centaines de Ko
OPERA_LOCATION = "0-20010-0-OPERA"
_OPERA_FILE = re.compile(r"OPERA@(\d{8}T\d{4})@0@DBZH\.h5$")
_TIME_DIMENSION = re.compile(r'<Dimension\s+name="time"[^>]*\bdefault="([^"]+)"')


@dataclass(frozen=True)
class Published:
    """La dernière image publiée par la source : la fin de sa période (époque UTC) et de quoi la lire."""

    epoch: int
    url: str


class WorldRadarCollector:
    """Ce que les routes, la santé et le pré-rendu lisent d'un collecteur radar (comme `RadarCollector`)."""

    source_model = ""
    attribution = ""
    health_name = ""
    interval_s = 300
    # Une image est demandée une fois ce délai passé après la fin de la précédente, puis toutes les 45 s jusqu'à ce qu'elle soit là.
    first_try_after_s = 300

    def __init__(self, client: httpx.AsyncClient, store: RadarStore, settings: Settings, area: RadarArea) -> None:
        self._client = client
        self.store = store
        self.area = area
        self._settings = settings
        self.nowcast = None  # la pluie prolongée n'existe qu'aux îles (voir `app/radar_world.py`, `mm_h_from_dbzh`)
        self.nowcast_error: str | None = None
        self.last_error: str | None = None
        self._last_try = 0.0
        # Serialize heavy OPERA HDF5 / GeoMet PNG decoding to cap peak memory usage.
        self._decode_lock = asyncio.Lock()
        self.on_new_frame: Callable[[RadarFrame, int], None] | None = None

    def enabled(self) -> bool:
        return self._settings.radar_enabled

    def due(self, now: float) -> bool:
        if now - self._last_try < RETRY_EVERY_S:
            return False
        epochs = self.store.epochs()
        return not epochs or now >= epochs[-1] + self.first_try_after_s

    @property
    def _headers(self) -> dict[str, str]:
        return {"User-Agent": self._settings.user_agent}

    async def refresh(self, now: float | None = None) -> bool:
        """Lit l'image publiée si elle est plus récente que la dernière gardée. Vrai si une image a été écrite."""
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
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                log.warning("radar %s : %s", self.area.slug, self.last_error)
                return False

    async def _latest(self, now: float) -> Published | None:
        raise NotImplementedError

    def _decode(self, content: bytes, published: Published) -> RadarFrame:
        raise NotImplementedError

    async def _download(self, url: str) -> bytes:
        resp = await self._client.get(url, headers=self._headers, timeout=60.0, follow_redirects=True)
        resp.raise_for_status()
        if len(resp.content) > MAX_FILE_BYTES:
            raise ValueError(f"fichier trop gros ({len(resp.content)} octets)")
        return resp.content

    async def _fetch_new(self, now: float) -> bool:
        published = await self._latest(now)
        self.last_error = None  # la source a répondu
        epochs = await asyncio.to_thread(self.store.epochs)
        if published is None or (epochs and published.epoch <= epochs[-1]):
            return False  # pas encore de nouvelle image : on redemandera dans 45 s
        content = await self._download(published.url)
        async with self._decode_lock:
            frame = await asyncio.to_thread(self._decode, content, published)
        await asyncio.to_thread(self.store.save, frame)
        await asyncio.to_thread(self.store.purge, now)
        stamp = await asyncio.to_thread(self.store.stamp, frame.epoch)
        if self.on_new_frame is not None and stamp is not None:
            try:
                self.on_new_frame(frame, stamp)
            except Exception:  # le pré-rendu des tuiles ne doit jamais coûter l'image radar
                log.exception("radar %s : pré-rendu des tuiles non lancé", self.area.slug)
        self.last_error = None
        return True

    async def run_forever(self) -> None:
        """Tâche de fond : une vérification par minute, une lecture seulement quand une image est due."""
        while True:
            try:
                await self.refresh()
            except Exception as exc:  # disque plein ou illisible avant la lecture : la tâche de fond doit survivre et réessayer
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                log.warning("radar %s : vérification interrompue : %s", self.area.slug, self.last_error)
            await asyncio.sleep(60)


def opera_latest(doc: object) -> Published | None:
    """Le composite `DBZH` le plus récent parmi les liens d'une réponse CoverageJSON de l'API ORD ; None s'il n'y en a pas."""
    if not isinstance(doc, dict):
        raise ValueError("réponse de l'API ORD illisible")
    best: Published | None = None
    for link in doc.get("links", []):
        href = link.get("href") if isinstance(link, dict) else None
        match = _OPERA_FILE.search(href) if isinstance(href, str) and href.startswith("https://") else None
        if match is None:
            continue
        epoch = int(datetime.strptime(match.group(1), "%Y%m%dT%H%M").replace(tzinfo=UTC).timestamp())
        if best is None or epoch > best.epoch:
            best = Published(epoch=epoch, url=href)
    return best


class OperaCollector(WorldRadarCollector):
    """Le composite européen OPERA (réflectivité maximale, 1 km, toutes les 5 minutes)."""

    source_model = "eumetnet-opera-dbzh"
    attribution = "Source : EUMETNET OPERA, composite radar européen (CC BY 4.0)"
    health_name = "opera-radar-europe"
    interval_s = 300
    first_try_after_s = 300 + 240  # publiée ~4,2 min après sa fin

    def __init__(self, client: httpx.AsyncClient, store: RadarStore, settings: Settings, area: RadarArea = EUROPE) -> None:
        super().__init__(client, store, settings, area)

    async def _latest(self, now: float) -> Published | None:
        # L'API date un composite du début de sa fenêtre (10 min avant le nom du fichier) : 40 minutes suffisent à voir le dernier.
        start = datetime.fromtimestamp(now, tz=UTC) - timedelta(minutes=40)
        end = datetime.fromtimestamp(now, tz=UTC)
        resp = await self._client.get(
            f"{self._settings.opera_api_url.rstrip('/')}/collections/observations/locations/{OPERA_LOCATION}",
            params={
                "datetime": f"{start:%Y-%m-%dT%H:%MZ}/{end:%Y-%m-%dT%H:%MZ}",
                "f": "CoverageJSON",
                "standard_name": "DBZH",
                "format": "ODIM",
            },
            headers=self._headers,
            timeout=self._settings.http_timeout_seconds,
        )
        if resp.status_code == 204:  # aucune donnée dans la fenêtre
            return None
        resp.raise_for_status()
        return opera_latest(resp.json())

    def _decode(self, content: bytes, published: Published) -> RadarFrame:
        frame = decode_opera(content)
        if frame.epoch != published.epoch:
            raise ValueError(f"le fichier finit à {frame.end:%H:%M}, son nom dit autre chose")
        return frame


def geomet_latest(capabilities: str) -> int:
    """La date (époque UTC) de la dernière image de la couche, lue dans ses capacités WMS (`default` de la dimension `time`)."""
    match = _TIME_DIMENSION.search(capabilities)
    if match is None:
        raise ValueError("aucune dimension de temps dans les capacités WMS")
    return int(datetime.fromisoformat(match.group(1).replace("Z", "+00:00")).timestamp())


class GeoMetCollector(WorldRadarCollector):
    """La mosaïque nord-américaine d'ECCC (`RADAR_1KM_RRAI`, toutes les 6 minutes)."""

    source_model = "eccc-radar-1km-rrai"
    # La phrase anglaise est celle que la licence d'ECCC donne quand aucune autre mention n'est demandée (texte lu le 30/11/2026).
    attribution = (
        "Source : ECCC (GeoMet), mosaïque radar nord-américaine (radars du Canada et des États-Unis). Contains information licenced "
        "under the Data Server End-use Licence of Environment and Climate Change Canada."
    )
    health_name = "eccc-radar-north-america"
    interval_s = 360
    first_try_after_s = 360

    def __init__(self, client: httpx.AsyncClient, store: RadarStore, settings: Settings, area: RadarArea = NORTH_AMERICA) -> None:
        super().__init__(client, store, settings, area)

    async def _latest(self, now: float) -> Published | None:
        base = self._settings.geomet_wms_url
        resp = await self._client.get(
            base,
            params={"service": "WMS", "version": "1.3.0", "request": "GetCapabilities", "layer": GEOMET_LAYER},
            headers=self._headers,
            timeout=self._settings.http_timeout_seconds,
        )
        resp.raise_for_status()
        epoch = geomet_latest(resp.text)
        query = httpx.QueryParams(
            {
                "service": "WMS",
                "version": "1.3.0",
                "request": "GetMap",
                "layers": GEOMET_LAYER,
                "styles": GEOMET_STYLE,
                "crs": "EPSG:3857",
                "bbox": ",".join(f"{v:.3f}" for v in NA_BBOX_3857),
                "width": str(NA_COLS),
                "height": str(NA_ROWS),
                "format": "image/png",
                "transparent": "true",
                "time": f"{datetime.fromtimestamp(epoch, tz=UTC):%Y-%m-%dT%H:%M:%SZ}",
            }
        )
        return Published(epoch=epoch, url=f"{base}?{query}")

    def _decode(self, content: bytes, published: Published) -> RadarFrame:
        return decode_geomet(content, datetime.fromtimestamp(published.epoch, tz=UTC))


WORLD_COLLECTORS: dict[str, type[WorldRadarCollector]] = {"europe": OperaCollector, "north-america": GeoMetCollector}
