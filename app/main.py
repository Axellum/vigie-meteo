"""Point d'entrée FastAPI de l'API Météo-France unifiée."""

import asyncio
import contextlib
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import LICENCE, SOURCE_CODE_URL, __version__
from app.aromeom_grid import AromeOmStore, find_window, merged_series
from app.aromepi_grid import STEP_SECONDS, STEPS, AromePiRun, rain_grid
from app.cache import CacheStore
from app.collectors.aromeom import ATTRIBUTION as AROMEOM_ATTRIBUTION
from app.collectors.aromeom import SOURCE_MODEL as AROMEOM_SOURCE_MODEL
from app.collectors.aromeom import AromeOmCollector
from app.collectors.aromepi import ATTRIBUTION as AROMEPI_ATTRIBUTION
from app.collectors.aromepi import SOURCE_MODEL as AROMEPI_SOURCE_MODEL
from app.collectors.aromepi import AromePiCollector, AromePiStore
from app.collectors.dpclim import ATTRIBUTION as DPCLIM_ATTRIBUTION
from app.collectors.dpclim import PROVIDER as DPCLIM_PROVIDER
from app.collectors.dpclim import SOURCE_MODEL as DPCLIM_SOURCE_MODEL
from app.collectors.dpclim import BusyError, StationDailyCollector, UpstreamError
from app.collectors.ensemble import (
    AROME_ATTRIBUTION,
    AROME_SOURCE_MODEL,
    ARPEGE_ATTRIBUTION,
    ARPEGE_SOURCE_MODEL,
    MEMBERS,
    PeAromeCollector,
    PeArpegeCollector,
    ProbabilityStore,
)
from app.collectors.forests import ATTRIBUTION as FORESTS_ATTRIBUTION
from app.collectors.forests import PROVIDER as FORESTS_PROVIDER
from app.collectors.forests import SOURCE_MODEL as FORESTS_SOURCE_MODEL
from app.collectors.forests import ForestsCollector
from app.collectors.meteofrance import (
    PIAF_ATTRIBUTION,
    PIAF_SOURCE_MODEL,
    PIAF_STEP_SECONDS,
    MeteoFranceNowcastCollector,
    PiafRun,
)
from app.collectors.open_meteo import OpenMeteoCollector
from app.collectors.radar import FRESH_WITHIN_S, RadarCollector, RadarStore
from app.collectors.radar_world import WORLD_COLLECTORS
from app.computed_tiles import MAX_WAIT_S, PairQueue
from app.config import Settings, get_settings, redact_secret
from app.metrics import (
    CONTENT_TYPE_LATEST,
    MetricsMiddleware,
    record_cache_request,
    render_metrics,
    start_event_loop_lag_monitor,
    stop_event_loop_lag_monitor,
)
from app.models import (
    CompactWeatherResponse,
    EnsembleBlock,
    ForestDepartment,
    ForestsResponse,
    FreshnessStatus,
    HealthResponse,
    OverseasResponse,
    OverseasStep,
    ProbabilitiesResponse,
    ProbabilityWindow,
    ProblemDetail,
    RadarComputedFrames,
    RadarFrameInfo,
    RadarFramesResponse,
    RadarLegendClass,
    RadarNowcastMotion,
    RadarNowcastResponse,
    RadarNowcastStep,
    RainNowcastBlock,
    RainNowcastFrameInfo,
    RainNowcastFramesResponse,
    ShortTermRainGridResponse,
    ShortTermResponse,
    ShortTermStep,
    SourceStatus,
    StationDailyResponse,
    TilePrerender,
    UnifiedWeatherResponse,
)
from app.piaf_grid import grid_bounds, piaf_tile_png
from app.quota import SharedQuota
from app.radar_grid import AREAS, MAX_ZOOM, METROPOLE, MIN_ZOOM, RadarFrame, legend, sample_both, tile_png
from app.radar_merge import COVERAGE_FILE, MAX_EPOCH_GAP_S, MergedEurope, MergedFrame, load_covered
from app.radar_motion import MAX_GAP_S, STEP_S, MotionField, MotionStore, computed_epochs, computed_tile_png
from app.radar_nowcast import ATTRIBUTION as NOWCAST_ATTRIBUTION
from app.radar_nowcast import ISLANDS as NOWCAST_ISLANDS
from app.radar_nowcast import MIN_MM_H as NOWCAST_MIN_MM_H
from app.radar_nowcast import SOURCE_MODEL as NOWCAST_SOURCE_MODEL
from app.radar_nowcast import STEP_S as NOWCAST_STEP_S
from app.radar_nowcast import STEPS as NOWCAST_STEPS
from app.radar_nowcast import NowcastStore, OutsideError, speed_and_origin
from app.radar_scale import TileStyle
from app.radar_world import WORLD_AREAS
from app.rain_model import IMAGES_NEEDED_S, LATEST, RainShadow
from app.security import ApiKeyMiddleware
from app.services.weather import WeatherAggregatorService
from app.tile_store import Prerenderer, TileStore

log = logging.getLogger(__name__)


def configure_logging(level: str) -> None:
    """Le journal de la passerelle sur la sortie d'erreur, au niveau `METEO_LOG_LEVEL` : uvicorn ne règle que le sien, et Python
    jetait sinon tout ce qui est sous « warning ». Un niveau inconnu vaut INFO."""
    logger = logging.getLogger("app")
    logger.setLevel(logging.getLevelNamesMapping().get(level.strip().upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s : %(message)s"))
        logger.addHandler(handler)


async def purge_cache_forever(cache: CacheStore, cfg: Settings) -> None:
    """Tâche de fond : vide du cache SQLite les entrées que plus rien ne peut servir (plus vieilles que la tolérance « périmé »).

    Les relevés DPClim et la météo des forêts gardent leurs entrées : leur propre logique les renouvelle (une commande par station et par jour).
    """
    while True:
        try:
            removed = await cache.apurge_older_than(cfg.max_stale_seconds, (DPCLIM_PROVIDER, FORESTS_PROVIDER))
            if removed:
                log.info("cache SQLite : %d entrées trop vieilles supprimées", removed)
        except sqlite3.Error as exc:  # une base occupée ou illisible : on réessaie au prochain tour
            log.warning("purge du cache SQLite en échec : %s", exc)
        await asyncio.sleep(cfg.cache_purge_interval_seconds)


def proxy_cache_control(status: SourceStatus, ttl_seconds: int) -> str:
    """`Cache-Control` d'un proxy Open-Meteo : le temps qui reste à l'entrée du cache (sa durée moins son âge) ; une réponse
    périmée (servie en panne) n'est pas gardée par le client, qui redemandera."""
    if status.status != "fresh":
        return "no-cache"
    return f"public, max-age={max(0, ttl_seconds - (status.age_seconds or 0))}"


# Au-delà, `/v1/health` ne dit plus « fresh ». PIAF publie un run toutes les 5 minutes, relevé en tâche de fond ; une station
# DPClim n'est relue qu'une fois par jour, à la demande.
PIAF_FRESH_WITHIN_S = 3600
DPCLIM_FRESH_WITHIN_S = 2 * 86400


def breaker_freshness(last_success_at: datetime | None, max_age_seconds: int) -> FreshnessStatus:
    """L'état d'une source d'après sa dernière réponse réussie : « fresh » jusqu'à `max_age_seconds`, « stale » au-delà. Un succès
    vieux de plusieurs jours ne prouve plus rien."""
    if last_success_at is None:
        return "unavailable"
    return "fresh" if (datetime.now(UTC) - last_success_at).total_seconds() <= max_age_seconds else "stale"


def ready_until(now: float, max_age: int) -> float:
    """Fin de validité d'une réponse prête : sa durée de cache HTTP (`max_age`), jamais au-delà de l'heure ronde suivante (heure du modèle)."""
    next_hour = (int(now) // 3600 + 1) * 3600
    return min(now + max_age, float(next_hour))


def ready_json(body: bytes, expires_at: float, now: float) -> Response:
    """Une réponse prête : ses octets tels quels, gardée par les clients le temps qui lui reste."""
    remaining = max(0, int(expires_at - now))
    return Response(content=body, media_type="application/json", headers={"Cache-Control": f"public, max-age={remaining}"})


def render_ready(model: Any) -> bytes:
    """Les octets qu'aurait envoyés FastAPI pour ce modèle de réponse (même encodage que `response_model`)."""
    return JSONResponse(content=jsonable_encoder(model)).body


def make_http_client(cfg: Settings) -> tuple[httpx.AsyncClient, SharedQuota | None]:
    """Le client HTTP de la passerelle : chaque requête vers le portail Météo-France passe par le limiteur de quota commun aux deux processus."""
    if cfg.meteofrance_quota_per_minute <= 0:
        return httpx.AsyncClient(), None
    path = cfg.meteofrance_quota_path or str(Path(cfg.db_path).resolve().parent / "meteofrance_quota.db")
    if cfg.db_path == ":memory:" and not cfg.meteofrance_quota_path:
        path = ":memory:"
    quota = SharedQuota(
        path,
        limit=cfg.meteofrance_quota_per_minute,
        reserve=cfg.meteofrance_quota_reserve,
        min_gap=cfg.meteofrance_quota_min_gap_ms / 1000.0,
    )
    return httpx.AsyncClient(event_hooks=quota.event_hooks()), quota


# Le rendu dessiné d'avance : celui que demandent les cartes. Les tuiles en classes sont dessinées à la demande.
PRERENDERED_STYLE: TileStyle = "smooth"
# Le paramètre `style` des routes de tuiles.
STYLE_QUERY = Query(
    "classes",
    description="`classes` : une couleur par classe de la légende. `smooth` : couleurs interpolées entre les seuils, mêmes pixels mouillés.",
)


def prerender_piaf(prerenderer: Prerenderer, run: PiafRun) -> None:
    """Pré-rendu des tuiles d'un nouveau run PIAF (toutes ses échéances)."""
    steps = [(int(run.step_time(k).timestamp()), partial(piaf_tile_png, grid, style=PRERENDERED_STYLE)) for k, grid in enumerate(run.steps)]
    prerenderer.piaf_run(int(run.run.timestamp()), steps, grid_bounds(run.steps[0]), PRERENDERED_STYLE)


def prerender_radar(prerenderer: Prerenderer, radar: RadarCollector, frame: RadarFrame, stamp: int) -> None:
    """Pré-rendu des tuiles d'une nouvelle image radar ; les dossiers des images purgées ou réécrites partent ensuite."""
    store = radar.store
    prerenderer.radar_frame(
        radar.area.slug,
        frame.epoch,
        stamp,
        partial(tile_png, frame, style=PRERENDERED_STYLE),
        radar.area.bounds,
        keep=lambda epoch, written: store.stamp(epoch) == written,
        style=PRERENDERED_STYLE,
    )


def prerender_latest_radar(prerenderer: Prerenderer, radar: RadarCollector) -> None:
    """La dernière image gardée d'une zone (au démarrage) : rien à faire si ses tuiles sont déjà sur disque."""
    epochs = radar.store.epochs()
    stamp = radar.store.stamp(epochs[-1]) if epochs else None
    frame = radar.store.load(epochs[-1]) if stamp is not None else None
    if frame is not None and stamp is not None:
        prerender_radar(prerenderer, radar, frame, stamp)


def prerender_merged(prerenderer: Prerenderer, merged: MergedEurope, epoch: int) -> None:
    """Pré-rendu des tuiles fusionnées d'une image d'Europe à partir d'un snapshot atomique décodé."""
    resolved = merged.resolve_served(epoch)
    if resolved is None:
        return
    prerenderer.radar_frame(
        merged.area.slug,
        epoch,
        resolved.stamp,
        partial(resolved.tile, style=PRERENDERED_STYLE),
        merged.area.bounds,
        keep=lambda kept, written: merged.stamp(kept) == written,
        style=PRERENDERED_STYLE,
    )


def prerender_france_frame(prerenderer: Prerenderer, radar: RadarCollector, merged: MergedEurope | None, frame: RadarFrame, stamp: int) -> None:
    """Une nouvelle image de la métropole : ses tuiles, et celles de l'image d'Europe (complète si OPERA est là, provisoire sinon)."""
    prerender_radar(prerenderer, radar, frame, stamp)
    if merged is not None:
        matched = [epoch for epoch in merged.europe.store.epochs() if abs(epoch - frame.epoch) <= MAX_EPOCH_GAP_S]
        if matched:
            for epoch in matched:
                prerender_merged(prerenderer, merged, epoch)
        else:
            prerender_merged(prerenderer, merged, frame.epoch)


def served_epochs(radar: Any) -> list[int]:
    """Les images complètes d'une zone, de la plus ancienne à la plus récente."""
    if isinstance(radar, MergedEurope):
        return [epoch for epoch, complete in radar.frames_status() if complete]
    return radar.store.epochs()


def served_stamp(radar: Any, epoch: int) -> int | None:
    """Le tampon d'une image complète, la même clé que ses tuiles ; None si elle n'est plus là."""
    return radar.complete_stamp(epoch) if isinstance(radar, MergedEurope) else radar.store.stamp(epoch)


def motion_between(tiles: TileStore, motions: MotionStore, radar: Any, start: tuple[int, int], end: tuple[int, int]) -> MotionField | None:
    """Le mouvement des averses entre deux images `(époque, tampon)` d'une zone (sur la seule grille d'OPERA pour l'Europe fusionnée)."""
    folder = tiles.radar_computed_dir(radar.area.slug, start, end)

    def load() -> tuple[RadarFrame, RadarFrame] | None:
        first, last = radar.store.load(start[0]), radar.store.load(end[0])
        return (first, last) if first is not None and last is not None and first.area is last.area else None

    return motions.fetch((radar.area.slug, start, end), folder / "motion.npz" if folder is not None else None, radar.area, load)


# Ce qu'il faut pour dessiner les tuiles calculées entre deux images : leur mouvement, puis les deux images décodées.
ComputedPair = tuple[MotionField, Any, Any]


def load_computed_pair(tiles: TileStore, motions: MotionStore, radar: Any, first: tuple[int, int], last: tuple[int, int]) -> ComputedPair | None:
    """La paire d'images `(époque, tampon)` d'une zone et son mouvement ; None si une image n'est plus là."""
    motion = motion_between(tiles, motions, radar, first, last)
    before, after = (radar.resolve_served(at, 1) if isinstance(radar, MergedEurope) else radar.store.load(at) for at, _ in (first, last))
    return (motion, before, after) if motion is not None and before is not None and after is not None else None


def draw_computed_tile(pair: ComputedPair, fraction: float, z: int, x: int, y: int, style: TileStyle) -> bytes:
    """Une tuile de l'image calculée à cette fraction du chemin entre les deux images de la paire."""

    def sampler(held: Any) -> Any:
        return partial(held.sample, z) if isinstance(held, MergedFrame) else lambda points: sample_both(held, z, points)[1]

    motion, before, after = pair
    return computed_tile_png(motion, sampler(before), sampler(after), fraction, z, x, y, style)


@dataclass(frozen=True)
class ComputedAhead:
    """Les tuiles calculées dessinées d'avance : dans quelle zone radar, sur quelle boîte, jusqu'à quel zoom."""

    slug: str
    bounds: tuple[float, float, float, float]
    max_zoom: int


# La métropole, sans la mer autour que la grille du radar couvre aussi.
METROPOLE_BOX = (-5.5, 41.2, 9.8, 51.3)


def computed_ahead(cfg: Settings, merged: MergedEurope | None) -> ComputedAhead | None:
    """La métropole, qui se regarde dans la mosaïque d'Europe quand elle y est fondue, sinon dans la sienne ; None si le pré-rendu est coupé."""
    if cfg.tiles_prerender_max_zoom < MIN_ZOOM or cfg.radar_computed_ahead_max_zoom < MIN_ZOOM:
        return None
    return ComputedAhead(METROPOLE.slug if merged is None else merged.area.slug, METROPOLE_BOX, cfg.radar_computed_ahead_max_zoom)


def prepare_motion(prerenderer: Prerenderer, motions: MotionStore, radar: Any, ahead: ComputedAhead | None = None) -> None:
    """Après une nouvelle image : le mouvement depuis la précédente, pour que la première tuile calculée ne l'attende pas ; puis, là où
    `ahead` le demande, les tuiles calculées entre les deux."""

    def job() -> None:
        epochs = served_epochs(radar)[-2:]
        if len(epochs) < 2 or not computed_epochs(*epochs):
            return
        pair = [(epoch, stamp) for epoch in epochs if (stamp := served_stamp(radar, epoch)) is not None]
        if len(pair) != 2 or motion_between(prerenderer.store, motions, radar, pair[0], pair[1]) is None:
            return
        if ahead is not None and ahead.slug == radar.area.slug:
            draw_ahead(pair[0], pair[1], ahead)

    def draw_ahead(first: tuple[int, int], last: tuple[int, int], ahead: ComputedAhead) -> None:
        held: list[ComputedPair] = []

        def draw(fraction: float, z: int, x: int, y: int) -> bytes:
            # Les images ne sont lues qu'à la première tuile à dessiner : aucune si l'autre processus s'en charge.
            if not held:
                loaded = load_computed_pair(prerenderer.store, motions, radar, first, last)
                if loaded is None:
                    raise LookupError(f"images {first[0]} et {last[0]} déjà purgées")
                held.append(loaded)
            return draw_computed_tile(held[0], fraction, z, x, y, PRERENDERED_STYLE)

        start, end = first[0], last[0]
        images = [(epoch, partial(draw, (epoch - start) / (end - start))) for epoch in computed_epochs(start, end)]
        prerenderer.computed_images(ahead.slug, first, last, images, ahead.bounds, ahead.max_zoom, PRERENDERED_STYLE)

    prerenderer.submit(f"mouvement {radar.area.slug}", job)


def prepare_on_new_frames(
    cfg: Settings, prerenderer: Prerenderer, motions: MotionStore, radars: dict[str, RadarCollector], merged: MergedEurope | None
) -> None:
    """Branche sur chaque collecteur radar ce qui se dessine à l'arrivée d'une de ses images."""
    ahead = computed_ahead(cfg, merged)
    for slug, radar in radars.items():
        view: Any = radar
        if slug == "europe" and merged is not None:
            view = merged
            radar.on_new_frame = lambda frame, _stamp, view=merged: prerender_merged(prerenderer, view, frame.epoch)
        elif slug == METROPOLE.slug:
            radar.on_new_frame = partial(prerender_france_frame, prerenderer, radar, merged)
        else:
            radar.on_new_frame = partial(prerender_radar, prerenderer, radar)
        if cfg.radar_computed:
            # Une image de la métropole complète aussi celle d'Europe : leur mouvement est préparé avec la leur.
            targets = [view] + ([merged] if slug == METROPOLE.slug and merged is not None else [])
            radar.on_new_frame = partial(after_new_frame, radar.on_new_frame, prerenderer, motions, targets, ahead)


def shadow_after_new_frame(
    previous: Callable[[RadarFrame, int], None] | None, prerenderer: Prerenderer, shadow: RainShadow, frame: RadarFrame, stamp: int
) -> None:
    """Une nouvelle image de la métropole : ses tuiles d'abord, puis le calcul en ombre de la pluie apprise, dans le même fil lent."""
    if previous is not None:
        previous(frame, stamp)

    epoch = frame.epoch  # l'heure seule : garder l'image (12 Mo) jusqu'à la fin des tuiles ne servirait à rien

    def job() -> None:
        shadow.run(epoch)

    prerenderer.submit("pluie apprise", job)


def rain_shadow_dir(cfg: Settings) -> Path:
    return Path(cfg.db_path).resolve().parent / "rain-shadow"


def watch_rain_model(cfg: Settings, prerenderer: Prerenderer, radar: RadarCollector) -> RainShadow | None:
    """Branche le calcul en ombre sur les images de la métropole, si `METEO_RAIN_MODEL_SHADOW` le demande. Aucune probabilité n'est servie."""
    if not cfg.rain_model_shadow:
        return None
    folder = radar.store.directory
    if radar.store.keep_seconds < IMAGES_NEEDED_S:
        log.warning("pluie apprise : images radar gardées %d min, il en faut %d ; rien ne sera calculé", radar.store.keep_seconds // 60, IMAGES_NEEDED_S // 60)
    # Un lecteur à part, sans image en mémoire : celles que gardent les tuiles ne sont pas chassées par les trois plus anciennes.
    images = RadarStore(folder, keep_seconds=radar.store.keep_seconds, memory_frames=0)
    shadow = RainShadow(
        rain_shadow_dir(cfg),
        images.load,
        partial(load_covered, folder / COVERAGE_FILE),
        keep_days=cfg.rain_model_keep_days,
    )
    radar.on_new_frame = partial(shadow_after_new_frame, radar.on_new_frame, prerenderer, shadow)
    log.info("pluie apprise : calculée en ombre dans %s, jamais servie", shadow.directory.name)
    return shadow


def after_new_frame(
    prerender: Callable[[RadarFrame, int], None] | None,
    prerenderer: Prerenderer,
    motions: MotionStore,
    radars: list[Any],
    ahead: ComputedAhead | None,
    frame: RadarFrame,
    stamp: int,
) -> None:
    """Une nouvelle image : ses tuiles d'abord, puis le mouvement qui y mène et les tuiles calculées à dessiner d'avance."""
    if prerender is not None:
        prerender(frame, stamp)
    for radar in radars:
        prepare_motion(prerenderer, motions, radar, ahead)


def create_app(
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Construit et configure l'application FastAPI (facilite aussi l'injection en tests)."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        cache = CacheStore(cfg.db_path)
        own_client = http_client is None
        if own_client:
            configure_logging(cfg.log_level)
        quota: SharedQuota | None = None
        if http_client is None:
            client, quota = make_http_client(cfg)
        else:
            client = http_client

        om_collector = OpenMeteoCollector(client, cache, cfg)
        now_collector = MeteoFranceNowcastCollector(client, cache, cfg)
        service = WeatherAggregatorService(om_collector, now_collector)

        app_instance.state.settings = cfg
        app_instance.state.quota = quota
        if cfg.db_path == ":memory:":
            tiles = TileStore(None)
        else:
            tiles_dir = Path(cfg.tiles_dir) if cfg.tiles_dir else Path(cfg.db_path).resolve().parent / "tiles"
            tiles = TileStore(tiles_dir, prerender_max_zoom=cfg.tiles_prerender_max_zoom)
        app_instance.state.tiles = tiles
        # Le pré-rendu n'est branché qu'avec les tâches de fond (client HTTP à nous) : les tests l'appellent eux-mêmes.
        prerenderer = Prerenderer(tiles)
        app_instance.state.prerenderer = prerenderer
        motions = MotionStore(lock_path=tiles.directory / "motion.lock" if tiles.directory is not None else None)
        app_instance.state.radar_motions = motions
        computed_queue = PairQueue()
        app_instance.state.radar_computing = computed_queue
        app_instance.state.cache = cache
        app_instance.state.om_collector = om_collector
        app_instance.state.now_collector = now_collector
        app_instance.state.weather_service = service

        radar_dir = Path(cfg.radar_dir) if cfg.radar_dir else Path(cfg.db_path).resolve().parent / "radar"
        # Un collecteur par zone ; la métropole garde le dossier d'avant (`radar/`), les autres ont `radar/<zone>/`.
        wanted = [name.strip() for name in cfg.radar_areas.split(",") if name.strip() in AREAS] or [METROPOLE.slug]
        radars: dict[str, RadarCollector] = {}
        nowcast_areas = {name.strip() for name in cfg.radar_nowcast_areas.split(",")} & set(NOWCAST_ISLANDS)
        nowcasts: dict[str, NowcastStore] = {}
        for slug in dict.fromkeys(wanted):
            area = AREAS[slug]
            directory = radar_dir if area is METROPOLE else radar_dir / area.slug
            if slug in nowcast_areas:
                nowcasts[slug] = NowcastStore(directory / "nowcast", area, blur=cfg.radar_nowcast_blur)
            radars[slug] = RadarCollector(
                client, RadarStore(directory, keep_seconds=cfg.radar_keep_minutes * 60, area=area), cfg, area, nowcasts.get(slug)
            )
        app_instance.state.radar_nowcasts = nowcasts
        # La métropole reste toujours servie (ses routes d'avant) : sans image si elle n'est pas dans la liste.
        radars.setdefault(METROPOLE.slug, RadarCollector(client, RadarStore(radar_dir, keep_seconds=cfg.radar_keep_minutes * 60), cfg))
        # Hors de France (`app/radar_world.py`) : OPERA en Europe, ECCC en Amérique du Nord, chacun dans `radar/<zone>/`.
        world_wanted = [name.strip() for name in cfg.radar_world_areas.split(",") if name.strip() in WORLD_AREAS]
        for slug in dict.fromkeys(world_wanted):
            area = WORLD_AREAS[slug]
            store = RadarStore(radar_dir / slug, keep_seconds=cfg.radar_world_keep_minutes * 60, area=area)
            radars[slug] = WORLD_COLLECTORS[slug](client, store, cfg, area)
        app_instance.state.radars = radars
        # La zone `europe` servie est la fusion d'OPERA et de la lame d'eau (`app/radar_merge.py`), pas OPERA seul : seulement si la
        # métropole est lue elle aussi (sinon il n'y aurait rien à fusionner et les images attendraient une lame d'eau qui ne vient pas).
        merged: MergedEurope | None = None
        europe = radars.get("europe")
        france = radars[METROPOLE.slug]
        if europe is not None and METROPOLE.slug in wanted and france.enabled():
            merged = MergedEurope(europe, france)
        views: dict[str, Any] = dict(radars)
        if merged is not None:
            views["europe"] = merged
        app_instance.state.radar_views = views
        app_instance.state.radar = radars[METROPOLE.slug]

        aromepi_dir = Path(cfg.aromepi_dir) if cfg.aromepi_dir else Path(cfg.db_path).resolve().parent / "aromepi"
        aromepi_store = AromePiStore(aromepi_dir, keep_runs=cfg.aromepi_keep_runs)
        aromepi = AromePiCollector(client, aromepi_store, cfg)
        app_instance.state.aromepi = aromepi

        aromeom_dir = Path(cfg.aromeom_dir) if cfg.aromeom_dir else Path(cfg.db_path).resolve().parent / "aromeom"
        aromeom = AromeOmCollector(client, AromeOmStore(aromeom_dir, keep_runs=cfg.aromeom_keep_runs), cfg)
        app_instance.state.aromeom = aromeom

        dpclim = StationDailyCollector(client, cache, cfg)
        app_instance.state.dpclim = dpclim
        forests = ForestsCollector(client, cache, cfg)
        app_instance.state.forests = forests

        pearome_dir = Path(cfg.pearome_dir) if cfg.pearome_dir else Path(cfg.db_path).resolve().parent / "pearome"
        pearome = PeAromeCollector(client, ProbabilityStore(pearome_dir, keep_runs=cfg.pearome_keep_runs), cfg)
        app_instance.state.pearome = pearome
        pearp_dir = Path(cfg.pearp_dir) if cfg.pearp_dir else Path(cfg.db_path).resolve().parent / "pearp"
        pearp = PeArpegeCollector(client, ProbabilityStore(pearp_dir, keep_runs=cfg.pearp_keep_runs), cfg)
        app_instance.state.pearp = pearp

        if own_client and tiles.enabled:
            now_collector.on_new_run = partial(prerender_piaf, prerenderer)
            prepare_on_new_frames(cfg, prerenderer, motions, radars, merged)
            watch_rain_model(cfg, prerenderer, france)
            await run_in_threadpool(tiles.drop_other_styles)
            # Après un redémarrage : la dernière image de chaque zone, si ses tuiles ne sont pas déjà toutes sur disque.
            for radar in radars.values():
                if radar is europe and merged is not None:
                    latest = await run_in_threadpool(merged.epochs)
                    if latest:
                        await run_in_threadpool(prerender_merged, prerenderer, merged, latest[-1])
                else:
                    await run_in_threadpool(prerender_latest_radar, prerenderer, radar)
        elif own_client and cfg.rain_model_shadow:
            log.warning("pluie apprise demandée mais non calculée : elle a besoin d'une base sur disque")

        radar_tasks = [
            asyncio.create_task(radar.run_forever())
            for slug, radar in radars.items()
            if (slug in wanted or slug in world_wanted) and radar.enabled() and own_client
        ]
        aromepi_task = asyncio.create_task(aromepi.run_forever()) if aromepi.enabled() and own_client else None
        aromeom_task = asyncio.create_task(aromeom.run_forever()) if aromeom.enabled() and own_client else None
        forests_task = asyncio.create_task(forests.run_forever()) if forests.enabled() and own_client else None
        pearome_task = asyncio.create_task(pearome.run_forever()) if pearome.enabled() and own_client else None
        pearp_task = asyncio.create_task(pearp.run_forever()) if pearp.enabled() and own_client else None
        purge_task = asyncio.create_task(purge_cache_forever(cache, cfg)) if own_client else None
        piaf_task = asyncio.create_task(now_collector.run_forever()) if now_collector.enabled() and own_client else None

        # Each uvicorn worker measures the lag of its own event loop (`meteo_api_asyncio_event_loop_lag_*`).
        lag_task = start_event_loop_lag_monitor()
        app_instance.state.event_loop_lag_task = lag_task
        try:
            yield
        finally:
            for task in (pearome_task, pearp_task, aromeom_task, forests_task, purge_task, piaf_task):
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
            if aromepi_task is not None:
                aromepi_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await aromepi_task
            for radar_task in radar_tasks:
                radar_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await radar_task
            await stop_event_loop_lag_monitor(lag_task)
            prerenderer.close()
            computed_queue.close()
            await cache.aclose()
            if own_client:
                await client.aclose()
            if quota is not None:
                await quota.aclose()

    app = FastAPI(
        title="Météo-France Unified API",
        version=__version__,
        description=(
            "API météo résiliente pour la France : fusion Open-Meteo (AROME HD + ARPEGE) "
            "et pluie dans l'heure officielle Météo-France (PIAF), "
            "avec cache SQLite WAL et circuit breaker. "
            f"Code libre ({LICENCE}) : {SOURCE_CODE_URL} ; les données gardent les conditions de leurs fournisseurs."
        ),
        license_info={"name": LICENCE, "identifier": LICENCE},
        lifespan=lifespan,
    )
    app.add_middleware(ApiKeyMiddleware, settings=cfg)
    app.add_middleware(MetricsMiddleware)

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        raw_detail = (
            json.dumps(exc.detail, ensure_ascii=False, default=str)
            if isinstance(exc.detail, (dict, list))
            else str(exc.detail)
        )
        safe_detail = redact_secret(raw_detail, cfg)
        problem = ProblemDetail(
            type=f"https://httpstatuses.com/{exc.status_code}",
            title=safe_detail,
            status=exc.status_code,
            detail=safe_detail,
            instance=redact_secret(str(request.url.path), cfg),
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=problem.model_dump(),
            media_type="application/problem+json",
            headers=exc.headers,  # `X-Aromepi-Runs` d'un 404 de `/v1/shortterm/grid`
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        raw_detail = json.dumps(exc.errors(), ensure_ascii=False, default=str)
        problem = ProblemDetail(
            type="https://httpstatuses.com/422",
            title="Unprocessable Entity",
            status=422,
            detail=redact_secret(raw_detail, cfg),
            instance=redact_secret(str(request.url.path), cfg),
        )
        return JSONResponse(
            status_code=422,
            content=problem.model_dump(),
            media_type="application/problem+json",
        )

    @app.get("/metrics", include_in_schema=False)
    async def metrics(request: Request) -> Response:
        """Expose zero-PII Prometheus metrics."""
        payload = await run_in_threadpool(render_metrics, request.app)
        return Response(content=payload, media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/health", response_model=HealthResponse, tags=["Supervision"])
    async def health(request: Request) -> HealthResponse:
        """Vérifie l'état de la base SQLite et des circuits breakers de chaque source."""
        cache: CacheStore = request.app.state.cache
        db_ok = await cache.aping()

        sources: dict[str, SourceStatus] = {}
        for provider, max_age_s in (("open-meteo", cfg.max_stale_seconds), ("meteofrance-nowcast", PIAF_FRESH_WITHIN_S)):
            st = await cache.aget_provider_state(provider)
            if provider.startswith("meteofrance") and cfg.meteofrance_api_key is None:
                status_val = "not_configured"
            elif st["circuit_open"]:
                status_val = "stale"
            else:
                status_val = breaker_freshness(st["last_success_at"], max_age_s)
                if status_val == "fresh" and provider == "meteofrance-nowcast":
                    now_collector: MeteoFranceNowcastCollector = request.app.state.now_collector
                    if await now_collector.latest_run_too_old(datetime.now(UTC)):  # le portail répond, mais ne publie plus
                        status_val = "stale"
            sources[provider] = SourceStatus(
                status=status_val,
                provider=provider,
                updated_at=st["last_success_at"],
                circuit_open=st["circuit_open"],
                last_error=st["last_error"],
            )

        for slug, radar in request.app.state.radars.items():
            epochs = await run_in_threadpool(radar.store.epochs)
            newest = epochs[-1] if epochs else None
            if not radar.enabled():
                radar_status = "not_configured"
            elif newest is not None and datetime.now(UTC).timestamp() - newest <= FRESH_WITHIN_S:
                radar_status = "fresh"
            else:
                radar_status = "stale" if newest is not None else "unavailable"
            name = radar.health_name
            sources[name] = SourceStatus(
                status=radar_status,
                provider=name,
                updated_at=datetime.fromtimestamp(newest, tz=UTC) if newest is not None else None,
                age_seconds=None if newest is None else max(0, int(datetime.now(UTC).timestamp() - newest)),
                last_error=radar.last_error,
            )
            nowcast = radar.nowcast
            if nowcast is not None:
                now_s = datetime.now(UTC).timestamp()
                latest, kept = await run_in_threadpool(lambda nc=nowcast, ts=now_s: (nc.latest(ts), nc.epochs()))
                sources[f"vigie-radar-nowcast-{slug}"] = SourceStatus(
                    status="fresh" if latest is not None else ("stale" if kept else "unavailable"),
                    provider=f"vigie-radar-nowcast-{slug}",
                    updated_at=datetime.fromtimestamp(kept[-1], tz=UTC) if kept else None,
                    age_seconds=max(0, int(now_s - kept[-1])) if kept else None,
                    last_error=radar.nowcast_error,
                )

        aromepi: AromePiCollector = request.app.state.aromepi
        latest_run = await run_in_threadpool(aromepi.store.latest)
        if not aromepi.enabled():
            aromepi_status = "not_configured"
        elif latest_run is not None and datetime.now(UTC) - latest_run.run <= timedelta(minutes=cfg.aromepi_max_age_minutes):
            aromepi_status = "fresh"
        else:
            aromepi_status = "stale" if latest_run is not None else "unavailable"
        sources["meteofrance-aromepi"] = SourceStatus(
            status=aromepi_status,
            provider="meteofrance-aromepi",
            updated_at=latest_run.run if latest_run is not None else None,
            age_seconds=None if latest_run is None else max(0, int((datetime.now(UTC) - latest_run.run).total_seconds())),
            last_error=aromepi.last_error,
        )

        aromeom: AromeOmCollector = request.app.state.aromeom
        om_runs = await run_in_threadpool(aromeom.store.latest_runs, 1)
        om_run = om_runs[0].run if om_runs else None
        if not aromeom.enabled():
            om_status = "not_configured"
        elif om_run is not None and datetime.now(UTC) - om_run <= timedelta(minutes=cfg.aromeom_max_age_minutes):
            om_status = "fresh"
        else:
            om_status = "stale" if om_run is not None else "unavailable"
        sources["meteofrance-aromeom"] = SourceStatus(
            status=om_status,
            provider="meteofrance-aromeom",
            updated_at=om_run,
            age_seconds=None if om_run is None else max(0, int((datetime.now(UTC) - om_run).total_seconds())),
            last_error=aromeom.last_error,
        )

        dpclim_state = await cache.aget_provider_state("meteofrance-dpclim")
        dpclim_collector: StationDailyCollector = request.app.state.dpclim
        if not dpclim_collector.enabled():
            dpclim_status = "not_configured"
        elif dpclim_state["circuit_open"]:
            dpclim_status = "stale"
        else:
            dpclim_status = breaker_freshness(dpclim_state["last_success_at"], DPCLIM_FRESH_WITHIN_S)
        sources["meteofrance-dpclim"] = SourceStatus(
            status=dpclim_status,
            provider="meteofrance-dpclim",
            updated_at=dpclim_state["last_success_at"],
            circuit_open=dpclim_state["circuit_open"],
            last_error=dpclim_state["last_error"],
        )

        forests_collector: ForestsCollector = request.app.state.forests
        forests_status, forests_checked = await forests_collector.ahealth()
        sources["meteofrance-forests"] = SourceStatus(
            status=forests_status,
            provider="meteofrance-forests",
            updated_at=datetime.fromtimestamp(forests_checked, tz=UTC) if forests_checked is not None else None,
            age_seconds=None if forests_checked is None else max(0, int(datetime.now(UTC).timestamp() - forests_checked)),
            last_error=forests_collector.last_error,
        )

        for state_name, provider, max_age in (
            ("pearome", "meteofrance-pearome", cfg.pearome_max_age_minutes),
            ("pearp", "meteofrance-pearp", cfg.pearp_max_age_minutes),
        ):
            collector = getattr(request.app.state, state_name)
            newest_run = await run_in_threadpool(collector.store.latest)
            if not collector.enabled():
                ensemble_status = "not_configured"
            elif newest_run is not None and datetime.now(UTC) - newest_run.run <= timedelta(minutes=max_age):
                ensemble_status = "fresh"
            else:
                ensemble_status = "stale" if newest_run is not None else "unavailable"
            sources[provider] = SourceStatus(
                status=ensemble_status,
                provider=provider,
                updated_at=newest_run.run if newest_run is not None else None,
                age_seconds=None if newest_run is None else max(0, int((datetime.now(UTC) - newest_run.run).total_seconds())),
                last_error=collector.last_error,
            )

        global_status = "ok" if db_ok and not sources["open-meteo"].circuit_open else "degraded"
        return HealthResponse(
            status=global_status,
            version=__version__,
            db_ok=db_ok,
            api_key_required=cfg.api_key is not None and bool(cfg.api_key.get_secret_value().strip()),
            sources=sources,
            tile_prerender={
                kind: TilePrerender(
                    source=stats.name,
                    finished_at=datetime.fromtimestamp(stats.finished_at, tz=UTC),
                    tiles=stats.tiles,
                    drawn=stats.written,
                    empty=stats.empty,
                    seconds=round(stats.seconds, 2),
                    png_kb=stats.png_bytes // 1024,
                )
                for kind, stats in sorted(request.app.state.prerenderer.snapshot_last().items())
            },
        )

    @app.get("/v1/weather", response_model=UnifiedWeatherResponse, tags=["Météo"])
    async def get_weather(
        request: Request,
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0, description="Latitude WGS84."),
        lon: float = Query(..., ge=-180.0, le=180.0, description="Longitude WGS84."),
        days: int = Query(default=4, ge=1, le=7, description="Nombre de jours de prévision (1 à 7)."),
    ) -> UnifiedWeatherResponse:
        """Retourne les prévisions fusionnées (AROME HD + ARPEGE) et la pluie à 1h.

        La réponse est gardée prête (ses octets) le temps de son `Cache-Control` et jamais au-delà de l'heure ronde : les
        requêtes suivantes sur le même point la reçoivent telle quelle, sans relire ni réencoder la prévision. Une réponse dont
        une source est périmée ou absente n'est pas gardée (la suivante redemande)."""
        cache: CacheStore = request.app.state.cache
        key = f"ready:weather:{lat!r}:{lon!r}:{days}"
        now = time.time()
        ready = await cache.aget_ready(key, now)
        if ready is not None:
            record_cache_request("sqlite_ready", "hit")
            return ready_json(*ready, now)
        record_cache_request("sqlite_ready", "miss")
        service: WeatherAggregatorService = request.app.state.weather_service
        result = await service.get_unified_weather(lat=lat, lon=lon, days=days)
        if result.sources["forecast"].status == "unavailable":
            raise HTTPException(status_code=503, detail="Source de prévision indisponible et aucun cache valide.")
        max_age = min(cfg.nowcast_ttl_seconds, 180)
        response.headers["Cache-Control"] = f"public, max-age={max_age}"
        if all(src.status not in ("stale", "unavailable") for src in result.sources.values()):
            now = time.time()
            expires = ready_until(now, max_age)
            if expires > now:
                body = await run_in_threadpool(render_ready, result)
                await cache.aset_ready(key, body, expires)
                return ready_json(body, expires, now)
        return result

    @app.get("/v1/compact", response_model=CompactWeatherResponse, tags=["Embarqué"])
    async def get_compact(
        request: Request,
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
    ) -> CompactWeatherResponse:
        """Payload ultra-léger (< 4 Ko) optimisé pour ESP32 / LVGL / écrans domotiques (gardé prêt comme `/v1/weather`)."""
        cache: CacheStore = request.app.state.cache
        key = f"ready:compact:{lat!r}:{lon!r}"
        now = time.time()
        ready = await cache.aget_ready(key, now)
        if ready is not None:
            record_cache_request("sqlite_ready", "hit")
            return ready_json(*ready, now)
        record_cache_request("sqlite_ready", "miss")
        service: WeatherAggregatorService = request.app.state.weather_service
        result = await service.get_compact_weather(lat=lat, lon=lon)
        if "forecast" in result.missing:  # comme `/v1/weather` : un 200 rempli de `null` ne dit pas la panne
            raise HTTPException(status_code=503, detail="Source de prévision indisponible et aucun cache valide.")
        response.headers["Cache-Control"] = "public, max-age=180"
        if not result.stale and not result.missing and result.temp_c is not None:
            now = time.time()
            expires = ready_until(now, 180)
            body = await run_in_threadpool(render_ready, result)
            await cache.aset_ready(key, body, expires)
            return ready_json(body, expires, now)
        return result

    @app.get("/v1/rain-nowcast", response_model=RainNowcastBlock, tags=["Météo"])
    async def get_rain_nowcast(
        request: Request,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
    ) -> RainNowcastBlock:
        """Retourne la pluie dans l'heure officielle ou le repli AROME HD 15 min."""
        service: WeatherAggregatorService = request.app.state.weather_service
        return await service.get_rain_nowcast(lat=lat, lon=lon)

    @app.get("/v1/rain-nowcast/frames", response_model=RainNowcastFramesResponse, tags=["Météo"])
    async def get_rain_nowcast_frames(request: Request, response: Response) -> RainNowcastFramesResponse:
        """Les échéances du dernier run PIAF (pas de 5 min, `METEO_PIAF_STEPS` : jusqu'à +60 min, +90 min avec 18) (chargé à la demande si besoin), pour afficher la pluie prévue en tuiles PNG."""
        now_collector: MeteoFranceNowcastCollector = request.app.state.now_collector
        run = await now_collector.ensure_run()
        if run is None:
            raise HTTPException(status_code=503, detail="Aucun run PIAF chargé pour l'instant.")
        response.headers["Cache-Control"] = "public, max-age=60"
        frames = [
            RainNowcastFrameInfo(
                epoch=int(run.step_time(idx).timestamp()),
                time_utc=run.step_time(idx),
                lead_minutes=(idx + 1) * (PIAF_STEP_SECONDS // 60),
            )
            for idx in range(len(run.steps))
        ]
        return RainNowcastFramesResponse(
            source_model=PIAF_SOURCE_MODEL,
            run_utc=run.run.astimezone(UTC),
            bounds=list(grid_bounds(run.steps[0])),
            min_zoom=MIN_ZOOM,
            max_zoom=MAX_ZOOM,
            step_seconds=PIAF_STEP_SECONDS,
            # Le run dans l'adresse : un nouveau run redessine les mêmes instants, une adresse sans run ne peut pas être immuable.
            tile_path=f"/v1/rain-nowcast/tiles/{{epoch}}/{{z}}/{{x}}/{{y}}.png?run={int(run.run.timestamp())}",
            legend=[RadarLegendClass(**entry) for entry in legend()],
            frames=frames,
            attribution=PIAF_ATTRIBUTION,
        )

    @app.get("/v1/rain-nowcast/tiles/{epoch}/{z}/{x}/{y}.png", tags=["Météo"], response_class=Response)
    async def get_rain_nowcast_tile(
        request: Request,
        epoch: int,
        z: int,
        x: int,
        y: int,
        run: int | None = Query(None, description="Run PIAF (epoch UTC) lu dans `tile_path` de `/v1/rain-nowcast/frames`."),
        style: TileStyle = STYLE_QUERY,
    ) -> Response:
        """Une tuile PNG (256 px, Web Mercator, zooms 3 à 10) d'une échéance du dernier run PIAF (chargé à la demande si besoin).

        Un nouveau run toutes les 5 minutes redessine les mêmes instants : la tuile n'est « immutable » que si `run` est donné et
        est le run qui l'a dessinée ; sinon elle est gardée 60 s (le run en mémoire peut être plus récent que celui du client, ou
        plus ancien dans l'autre processus). Le run dessiné est dans l'en-tête `X-Piaf-Run`.
        """
        if not (MIN_ZOOM <= z <= MAX_ZOOM) or not (0 <= x < 2**z) or not (0 <= y < 2**z):
            raise HTTPException(status_code=404, detail="Tuile hors de la carte.")
        tiles: TileStore = request.app.state.tiles
        if run is not None and tiles.enabled:
            # La tuile du run demandé déjà sur disque (pré-rendue, ou dessinée par l'un des deux processus) : servie sans attendre
            # le run en mémoire, même juste après un redémarrage.
            kept = await run_in_threadpool(tiles._read_raw, tiles.piaf_tile(run, epoch, z, x, y, style))
            if kept is not None:
                record_cache_request("tile_store", "hit")
                return Response(
                    content=kept,
                    media_type="image/png",
                    headers={"Cache-Control": "public, max-age=3600, immutable", "X-Piaf-Run": str(run)},
                )
        now_collector: MeteoFranceNowcastCollector = request.app.state.now_collector
        piaf = await now_collector.ensure_run(required_epoch=epoch)
        if piaf is None:
            raise HTTPException(status_code=503, detail="Aucun run PIAF chargé pour l'instant.")
        grid = piaf.step_for_epoch(epoch)
        if grid is None:
            raise HTTPException(status_code=404, detail="Échéance PIAF inconnue dans le run courant.")
        drawn = int(piaf.run.timestamp())
        png = await run_in_threadpool(tiles.fetch, tiles.piaf_tile(drawn, epoch, z, x, y, style), partial(piaf_tile_png, grid, z, x, y, style))
        return Response(
            content=png,
            media_type="image/png",
            headers={
                "Cache-Control": "public, max-age=3600, immutable" if run == drawn else "public, max-age=60",
                "X-Piaf-Run": str(drawn),
            },
        )

    @app.get("/v1/shortterm", response_model=ShortTermResponse, tags=["Météo"])
    async def get_shortterm(
        request: Request,
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
    ) -> ShortTermResponse:
        """Grêle, rafales, visibilité, type et cumul de précipitation des 6 prochaines heures (AROME-PI, pas de 15 minutes) autour d'un point.

        La carte du dernier run est lue en mémoire : le coût ne dépend pas du nombre de points. 404 hors de la métropole et de la Corse,
        503 sans run récent (le client garde alors sa météo habituelle)."""
        aromepi: AromePiCollector = request.app.state.aromepi
        run = await run_in_threadpool(aromepi.store.latest)
        now = datetime.now(UTC)
        if run is None or now - run.run > timedelta(minutes=cfg.aromepi_max_age_minutes):
            raise HTTPException(status_code=503, detail="Aucun run AROME-PI récent.")
        values = run.point(lat, lon)
        if values is None:
            raise HTTPException(status_code=404, detail="Point hors de la zone AROME-PI (métropole et Corse).")
        steps = []
        for k in range(len(values["gust_kmh"])):
            end = run.run + timedelta(seconds=STEP_SECONDS * (k + 1))
            if end < now:
                continue  # échéance déjà entièrement passée
            steps.append(
                ShortTermStep(
                    time=end,
                    wind_gust_kmh=values["gust_kmh"][k],
                    hail_kg_m2=values["hail_kg_m2"][k],
                    visibility_m=values["visibility_m"][k],
                    precip_type=values["precip_type"][k],
                    rain_mm=values["rain_mm"][k],
                )
            )
        if not steps:
            raise HTTPException(status_code=503, detail="Aucun run AROME-PI récent.")
        response.headers["Cache-Control"] = "public, max-age=300"
        return ShortTermResponse(source_model=AROMEPI_SOURCE_MODEL, attribution=AROMEPI_ATTRIBUTION, run=run.run, steps=steps)

    rain_grids: dict[tuple[int, int], bytes] = {}  # (run, échéance) -> réponse prête : une échéance d'un run ne change plus
    rain_grids_lock = threading.Lock()

    def rain_grid_body(run: AromePiRun, step: int) -> bytes | None:
        key = (int(run.run.timestamp()), step)
        with rain_grids_lock:
            body = rain_grids.get(key)
        if body is None:
            payload = rain_grid(run, step)
            if payload is None:
                return None
            model = ShortTermRainGridResponse(source_model=AROMEPI_SOURCE_MODEL, attribution=AROMEPI_ATTRIBUTION, **payload)
            body = model.model_dump_json().encode()
            with rain_grids_lock:
                if len(rain_grids) >= 3 * STEPS:
                    rain_grids.clear()
                rain_grids[key] = body
        return body

    older_run: list[AromePiRun] = []  # le dernier run plus ancien chargé (21 Mo) : pas relu pour chacune de ses échéances
    older_run_lock = threading.Lock()

    def held_run(store: AromePiStore, epoch: int | None) -> tuple[AromePiRun | None, list[int]]:
        """Le run demandé (le plus récent sans `run`) et les runs gardés."""
        epochs = store.epochs()
        latest = store.latest()
        if epoch is None or (latest is not None and int(latest.run.timestamp()) == epoch):
            return latest, epochs
        if epoch not in epochs:
            return None, epochs
        with older_run_lock:
            if older_run and int(older_run[0].run.timestamp()) == epoch:
                return older_run[0], epochs
            loaded = store.load(epoch)
            if loaded is not None:
                older_run[:] = [loaded]
            return loaded, epochs

    @app.get(
        "/v1/shortterm/grid",
        response_model=ShortTermRainGridResponse,
        tags=["Météo"],
        responses={404: {"description": "Run non gardé, ou échéance hors du run."}, 503: {"description": "Aucun run AROME-PI récent."}},
    )
    async def get_shortterm_grid(
        request: Request,
        run: int | None = Query(None, description="Heure du run (secondes Unix, UTC) ; le plus récent sans elle."),
        step: int = Query(..., ge=1, le=STEPS, description="Échéance de 15 minutes, de 1 (+15 min) à 24 (+6 h)."),
    ) -> Response:
        """La pluie des 15 minutes d'une échéance AROME-PI sur toute la grille de la France et de la Corse (blocs de 0,04°).

        La grille que la passerelle garde déjà pour `/v1/shortterm` : la carte de la pluie au quart d'heure de Vigie la lit ici au lieu de
        redemander le même run au portail. Un run n'est servi que complet. L'en-tête `X-Aromepi-Runs` liste les runs gardés (secondes Unix),
        aussi sur un 404 : le lecteur sait alors que la route existe et que le run viendra. Réponse immuable (une échéance ne change plus)."""
        aromepi: AromePiCollector = request.app.state.aromepi
        found, epochs = await run_in_threadpool(held_run, aromepi.store, run)
        held = {"X-Aromepi-Runs": ",".join(str(e) for e in epochs)}
        if found is None:
            if run is None:
                raise HTTPException(status_code=503, detail="Aucun run AROME-PI récent.", headers=held)
            raise HTTPException(status_code=404, detail="Run AROME-PI non gardé (pas encore lu, ou trop ancien).", headers=held)
        if run is None and datetime.now(UTC) - found.run > timedelta(minutes=cfg.aromepi_max_age_minutes):
            raise HTTPException(status_code=503, detail="Aucun run AROME-PI récent.", headers=held)
        body = await run_in_threadpool(rain_grid_body, found, step)
        if body is None:
            raise HTTPException(status_code=404, detail="Pas de pluie pour cette échéance dans ce run.", headers=held)
        cache = "public, max-age=86400, immutable" if run is not None else "public, max-age=300"
        return Response(content=body, media_type="application/json", headers={"Cache-Control": cache, **held})

    @app.get("/v1/overseas", response_model=OverseasResponse, tags=["Météo"])
    async def get_overseas(
        request: Request,
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
    ) -> OverseasResponse:
        """Prévision horaire AROME-OM (Météo-France, outre-mer) d'un point : température, humidité, vent, rafales, pression, nébulosité et pluie, jusqu'à +48 h.

        Les dernières heures de deux runs sont recollées (le plus récent l'emporte). Le point est lu au nœud de 0,025° le plus proche. 404 hors des fenêtres
        servies (Guadeloupe, Martinique, Saint-Martin, Saint-Barthélemy, Guyane, La Réunion, Mayotte, Nouvelle-Calédonie, îles de la Société, Tuamotu de l'ouest et
        Australes), 503 sans run récent."""
        aromeom: AromeOmCollector = request.app.state.aromeom
        runs = await run_in_threadpool(aromeom.store.latest_runs, 2)
        now = datetime.now(UTC)
        window = find_window(lat, lon)
        if window is None:
            raise HTTPException(status_code=404, detail="Point hors des fenêtres AROME-OM servies.")
        if not runs or now - runs[0].run > timedelta(minutes=cfg.aromeom_max_age_minutes):
            raise HTTPException(status_code=503, detail="Aucun run AROME-OM récent.")
        series = await run_in_threadpool(merged_series, runs, lat, lon)
        node = runs[0].node_latlon(lat, lon)
        if series is None or node is None:
            raise HTTPException(status_code=404, detail="Point hors des fenêtres AROME-OM servies.")
        steps = [OverseasStep(time=when, **row) for when, row in series if when >= now - timedelta(hours=1)]
        if not steps:
            raise HTTPException(status_code=503, detail="Aucun run AROME-OM récent.")
        response.headers["Cache-Control"] = "public, max-age=900"
        return OverseasResponse(
            source_model=AROMEOM_SOURCE_MODEL,
            attribution=AROMEOM_ATTRIBUTION,
            window=window.name,
            utc_offset_s=window.utc_offset_s,
            run=runs[0].run,
            nearest_node={"lat": node[0], "lon": node[1]},
            steps=steps,
        )

    @app.get("/v1/station-daily", response_model=StationDailyResponse, tags=["Climat"])
    async def get_station_daily(
        request: Request,
        response: Response,
        station: str = Query(..., pattern=r"^\d{8}$", description="Numéro Météo-France de la station (8 chiffres), par exemple celui d'une fiche climatologique."),
        days: int = Query(7, ge=1, le=14),
    ) -> StationDailyResponse:
        """Les derniers jours mesurés par une station (température minimale et maximale, pluie, vent moyen et rafale), depuis les relevés quotidiens de Météo-France (DPClim).

        Hier n'est disponible qu'après 11 h 30 UTC. Le portail est interrogé une fois par station et par jour, et au plus une fois par heure tant que sa réponse manque ou est incomplète. 503 si le portail ne répond pas
        ou si trop de commandes attendent ; une station sans mesure donne `days` vide."""
        collector: StationDailyCollector = request.app.state.dpclim
        if not collector.enabled():
            raise HTTPException(status_code=503, detail="Relevés de stations non configurés.")
        try:
            rows, last, fetched = await collector.daily(station, days)
        except BusyError as exc:
            raise HTTPException(status_code=503, detail="Trop de demandes de relevés en attente, réessayer plus tard.", headers={"Retry-After": "30"}) from exc
        except UpstreamError as exc:
            raise HTTPException(status_code=503, detail="Relevés de Météo-France indisponibles.") from exc
        response.headers["Cache-Control"] = "public, max-age=3600"
        return StationDailyResponse(
            source_model=DPCLIM_SOURCE_MODEL, attribution=DPCLIM_ATTRIBUTION, station=station, last_day=last, fetched_at=fetched, days=rows
        )

    @app.get("/v1/forests", response_model=ForestsResponse, tags=["Météo"])
    async def get_forests(
        request: Request,
        response: Response,
        department: str | None = Query(None, pattern=r"^(\d{2}|2A|2B)$", description="Code du département (`13`, `2A`...) ; absent = tous."),
    ) -> ForestsResponse:
        """La Météo des forêts (danger de feux de forêt, niveaux 1 à 4 pour J+1 et J+2) : `status` vaut `available` quand Météo-France publie (de juin à septembre), `out_of_season` sinon."""
        collector: ForestsCollector = request.app.state.forests
        if not collector.enabled():
            raise HTTPException(status_code=503, detail="Météo des forêts non configurée.")
        latest = await collector.alatest()
        if latest is None:
            raise HTTPException(status_code=503, detail="Météo des forêts pas encore lue.")
        payload, checked = latest
        departments = [ForestDepartment.model_validate(raw) for raw in payload["departments"]]
        if department is not None:
            departments = [d for d in departments if d.department == department]
        response.headers["Cache-Control"] = "public, max-age=600"
        return ForestsResponse(
            source_model=FORESTS_SOURCE_MODEL,
            attribution=FORESTS_ATTRIBUTION,
            status=payload["state"],
            reference_time=payload.get("reference_time"),
            checked_at=datetime.fromtimestamp(checked, tz=UTC),
            departments=departments,
        )

    @app.get("/v1/probabilities", response_model=ProbabilitiesResponse, tags=["Météo"])
    async def get_probabilities(
        request: Request,
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
    ) -> ProbabilitiesResponse:
        """Probabilités des prévisions d'ensemble de Météo-France autour d'un point : PE-AROME (tranches de 3 h, jusqu'à +51 h : pluie, neige, rafales,
        grêle, orage) et PE-ARPEGE (24 h, jusqu'à +96 h : pluie). Les cartes du dernier run sont lues en mémoire : le coût ne dépend pas du nombre
        de points. Un run plus vieux que son âge de fraîcheur mais plus jeune que son âge de service est servi, marqué `stale` (ses fenêtres déjà passées
        sont retirées) : quand Météo-France refuse les téléchargements, le dernier run reçu vaut mieux qu'une erreur. 404 hors de la métropole et de la
        Corse, 503 sans run assez récent pour être servi."""
        now = datetime.now(UTC)
        blocks: dict[str, EnsembleBlock | None] = {}
        have_run = False
        for state_name, model, credit, window_hours, max_age, serve_max_age in (
            ("pearome", AROME_SOURCE_MODEL, AROME_ATTRIBUTION, 3, cfg.pearome_max_age_minutes, cfg.pearome_serve_max_age_minutes),
            ("pearp", ARPEGE_SOURCE_MODEL, ARPEGE_ATTRIBUTION, 24, cfg.pearp_max_age_minutes, cfg.pearp_serve_max_age_minutes),
        ):
            collector = getattr(request.app.state, state_name)
            run = await run_in_threadpool(collector.store.latest)
            blocks[state_name] = None
            if run is None or now - run.run > timedelta(minutes=max(max_age, serve_max_age)):
                continue
            have_run = True
            values = run.point(lat, lon)
            if values is None:
                continue
            by_hour: dict[int, dict[str, int]] = {}
            for key, per_hour in values.items():
                for hour, pct in per_hour.items():
                    by_hour.setdefault(hour, {})[key] = pct
            windows = [
                ProbabilityWindow(time=run.run + timedelta(hours=hour), window_hours=window_hours, probability_pct=by_hour[hour])
                for hour in sorted(by_hour)
                if run.run + timedelta(hours=hour) >= now
            ]
            if windows:
                blocks[state_name] = EnsembleBlock(
                    source_model=model,
                    attribution=credit,
                    run=run.run,
                    members=MEMBERS,
                    windows=windows,
                    stale=now - run.run > timedelta(minutes=max_age),
                )
        if blocks["pearome"] is None and blocks["pearp"] is None:
            if have_run:
                raise HTTPException(status_code=404, detail="Point hors de la zone des prévisions d'ensemble (métropole et Corse).")
            raise HTTPException(status_code=503, detail="Aucun run des prévisions d'ensemble assez récent pour être servi.")
        response.headers["Cache-Control"] = "public, max-age=600"
        return ProbabilitiesResponse(arome=blocks["pearome"], arpege=blocks["pearp"])

    def radar_of(request: Request, slug: str) -> Any:
        """Ce que sert une zone : son collecteur, ou la fusion d'OPERA et de la lame d'eau pour `europe`."""
        radar = request.app.state.radar_views.get(slug)
        if radar is None:
            raise HTTPException(status_code=404, detail="Zone radar inconnue : " + ", ".join(request.app.state.radar_views) + ".")
        return radar

    async def frames_of(request: Request, response: Response, slug: str) -> RadarFramesResponse:
        radar = radar_of(request, slug)
        if isinstance(radar, MergedEurope):
            frame_items = await run_in_threadpool(radar.frames_status)
        else:
            raw_epochs = await run_in_threadpool(radar.store.epochs)
            frame_items = [(e, True) for e in raw_epochs]
        if not frame_items:
            raise HTTPException(status_code=503, detail="Aucune image radar pour l'instant.")
        area = radar.area
        response.headers["Cache-Control"] = "public, max-age=60"
        tile_path = (
            "/v1/radar/tiles/{epoch}/{z}/{x}/{y}.png"
            if area is METROPOLE
            else f"/v1/radar/{area.slug}/tiles/{{epoch}}/{{z}}/{{x}}/{{y}}.png"
        )
        return RadarFramesResponse(
            area=area.slug,
            source_model=radar.source_model,
            attribution=radar.attribution,
            interval_minutes=radar.interval_s // 60,
            bounds=list(area.bounds),
            min_zoom=MIN_ZOOM,
            max_zoom=MAX_ZOOM,
            tile_path=tile_path,
            legend=[RadarLegendClass(**entry) for entry in legend()],
            frames=[
                RadarFrameInfo(
                    time=datetime.fromtimestamp(e, tz=UTC),
                    epoch=e,
                    complete=done,
                    stamp=str(e) if done else f"{e}-0",
                )
                for e, done in frame_items
            ],
            computed=RadarComputedFrames(
                step_seconds=STEP_S,
                max_gap_seconds=MAX_GAP_S,
                tile_path=f"/v1/radar/{area.slug}/computed/{{start}}/{{end}}/{{epoch}}/{{z}}/{{x}}/{{y}}.png",
            )
            if cfg.radar_computed
            else None,
        )

    def _parse_tile_stamp(raw_stamp: str, complete_query: int | None) -> tuple[int, int | None]:
        want = complete_query
        if "-" in raw_stamp:
            epoch_part, bit_part = raw_stamp.split("-", 1)
            if not epoch_part.isdecimal() or bit_part not in ("0", "1"):
                raise HTTPException(status_code=422, detail="Tampon d'image radar invalide.")
            bit = int(bit_part)
            if want is not None and want != bit:
                raise HTTPException(status_code=404, detail="Tampon de complétude incohérent.")
            return int(epoch_part), bit
        if raw_stamp.lstrip("-").isdecimal():
            return int(raw_stamp), want
        raise HTTPException(status_code=422, detail="Date d'image radar invalide.")

    async def tile_of(
        request: Request,
        slug: str,
        epoch: int,
        z: int,
        x: int,
        y: int,
        want_complete: int | None = None,
        style: TileStyle = "classes",
    ) -> Response:
        radar = radar_of(request, slug)
        if not (0 <= z <= MAX_ZOOM) or not (0 <= x < 2**z) or not (0 <= y < 2**z):
            raise HTTPException(status_code=404, detail="Tuile hors de la carte.")
        tiles: TileStore = request.app.state.tiles
        if isinstance(radar, MergedEurope):
            resolved = await run_in_threadpool(radar.resolve_served, epoch, want_complete)
            if resolved is None:
                raise HTTPException(status_code=404, detail="Image radar inconnue ou déjà purgée.")
            png = await run_in_threadpool(
                tiles.fetch,
                tiles.radar_tile(radar.area.slug, epoch, resolved.stamp, z, x, y, style),
                lambda: resolved.tile(z, x, y, style),
            )
            if png is None:
                raise HTTPException(status_code=404, detail="Image radar inconnue ou déjà purgée.")
            if resolved.complete:
                cache_control = "public, max-age=86400, immutable"
            elif want_complete == 0:
                # Provisional-pinned address (`{epoch}-0` or `?complete=0`): immutable under its own provisional URL.
                cache_control = "public, max-age=300, immutable"
            else:
                cache_control = "public, max-age=60"
            return Response(
                content=png,
                media_type="image/png",
                headers={
                    "Cache-Control": cache_control,
                    "X-Radar-Complete": "1" if resolved.complete else "0",
                },
            )
        if want_complete == 0:
            raise HTTPException(status_code=404, detail="Image radar déjà complète.")
        stamp = await run_in_threadpool(radar.store.stamp, epoch)
        if stamp is None:
            raise HTTPException(status_code=404, detail="Image radar inconnue ou déjà purgée.")

        def draw() -> bytes | None:
            frame = radar.store.load(epoch)
            return tile_png(frame, z, x, y, style) if frame is not None else None

        png = await run_in_threadpool(tiles.fetch, tiles.radar_tile(radar.area.slug, epoch, stamp, z, x, y, style), draw)
        if png is None:
            raise HTTPException(status_code=404, detail="Image radar inconnue ou déjà purgée.")
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "public, max-age=86400, immutable"})

    @app.get("/v1/radar/frames", response_model=RadarFramesResponse, tags=["Radar"])
    async def get_radar_frames(request: Request, response: Response) -> RadarFramesResponse:
        """Les images de la mosaïque radar de la métropole (lame d'eau) gardées, toutes les 5 minutes (comme `/v1/radar/france/frames`)."""
        return await frames_of(request, response, METROPOLE.slug)

    @app.get("/v1/rain-model/inputs", tags=["Radar"], response_class=Response)
    async def get_rain_model_inputs(request: Request) -> Response:
        """Pour vigie-api : ce que le radar voit autour de chaque pluviomètre public, à la dernière image (`.npz`, voir `app/data/rain-model.md`).

        Des entrées de calcul, pas une mesure de pluie ni une prévision à montrer. 404 quand le calcul en ombre est coupé ou n'a encore rien fait."""
        cfg: Settings = request.app.state.settings
        try:
            if not cfg.rain_model_shadow:
                raise FileNotFoundError
            body = await run_in_threadpool((rain_shadow_dir(cfg) / LATEST).read_bytes)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Pluie apprise : calcul coupé, ou rien encore.") from None
        return Response(body, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    @app.get("/v1/radar/tiles/{stamp}/{z}/{x}/{y}.png", tags=["Radar"], response_class=Response)
    async def get_radar_tile(
        request: Request,
        stamp: str,
        z: int,
        x: int,
        y: int,
        complete: int | None = Query(default=None, ge=0, le=1),
        style: TileStyle = STYLE_QUERY,
    ) -> Response:
        """Une tuile PNG (256 px, Web Mercator) d'une image radar de la métropole ; l'adresse contient la date, donc elle ne change jamais."""
        epoch, want = _parse_tile_stamp(stamp, complete)
        return await tile_of(request, METROPOLE.slug, epoch, z, x, y, want, style)

    @app.get("/v1/radar/{area}/frames", response_model=RadarFramesResponse, tags=["Radar"])
    async def get_radar_area_frames(request: Request, response: Response, area: str) -> RadarFramesResponse:
        """Les images d'une mosaïque radar gardées : Météo-France (`france`, `antilles`, `reunion`, `new-caledonia`, toutes les 5 min),
        le composite européen OPERA (`europe`, 5 min) et la mosaïque nord-américaine d'ECCC (`north-america`, 6 min)."""
        return await frames_of(request, response, area)

    @app.get("/v1/radar/{area}/nowcast", response_model=RadarNowcastResponse, tags=["Radar"])
    async def get_radar_area_nowcast(
        request: Request,
        response: Response,
        area: str,
        lat: float = Query(..., ge=-90, le=90),
        lon: float = Query(..., ge=-180, le=180),
    ) -> RadarNowcastResponse:
        """La pluie des 30 prochaines minutes en un point des îles (Martinique, Guadeloupe) : la dernière image radar prolongée par
        le mouvement des averses mesuré sur les 30 dernières minutes, 6 pas de 5 min (0 sous 0,5 mm/h). Rien au-delà de 30 min."""
        nowcast: NowcastStore | None = request.app.state.radar_nowcasts.get(area)
        if nowcast is None:
            raise HTTPException(status_code=404, detail="Pas de pluie prolongée pour cette zone : " + ", ".join(request.app.state.radar_nowcasts) + ".")
        try:
            point = await run_in_threadpool(nowcast.forecast, lat, lon, datetime.now(UTC).timestamp())
        except OutsideError as exc:
            raise HTTPException(status_code=404, detail=f"Point hors des îles servies ({exc}).") from exc
        if point is None:
            raise HTTPException(status_code=503, detail="Pas d'image radar récente pour prolonger la pluie.")
        speed, origin = speed_and_origin(point.vec)
        response.headers["Cache-Control"] = "public, max-age=60"
        end = point.radar_epoch
        return RadarNowcastResponse(
            area=area,
            island=point.island,
            latitude=lat,
            longitude=lon,
            radar_time=datetime.fromtimestamp(end, tz=UTC),
            interval_minutes=NOWCAST_STEP_S // 60,
            horizon_minutes=NOWCAST_STEPS * NOWCAST_STEP_S // 60,
            min_mm_h=NOWCAST_MIN_MM_H,
            steps=[
                RadarNowcastStep(
                    start=datetime.fromtimestamp(end + k * NOWCAST_STEP_S, tz=UTC),
                    end=datetime.fromtimestamp(end + (k + 1) * NOWCAST_STEP_S, tz=UTC),
                    mm_h=rate,
                )
                for k, rate in enumerate(point.rates_mm_h)
            ],
            motion=RadarNowcastMotion(state=point.state, speed_kmh=speed, from_deg=origin),
            source_model=NOWCAST_SOURCE_MODEL,
            attribution=NOWCAST_ATTRIBUTION,
        )

    @app.get("/v1/radar/{area}/tiles/{stamp}/{z}/{x}/{y}.png", tags=["Radar"], response_class=Response)
    async def get_radar_area_tile(
        request: Request,
        area: str,
        stamp: str,
        z: int,
        x: int,
        y: int,
        complete: int | None = Query(default=None, ge=0, le=1),
        style: TileStyle = STYLE_QUERY,
    ) -> Response:
        """Une tuile PNG (256 px, Web Mercator) d'une image d'une mosaïque radar ; l'adresse contient son tampon (`{epoch}` ou `{epoch}-0` / `{epoch}-1`)."""
        epoch, want = _parse_tile_stamp(stamp, complete)
        return await tile_of(request, area, epoch, z, x, y, want, style)

    @app.get("/v1/radar/{area}/computed/{start}/{end}/{epoch}/{z}/{x}/{y}.png", tags=["Radar"], response_class=Response)
    async def get_radar_computed_tile(
        request: Request, area: str, start: int, end: int, epoch: int, z: int, x: int, y: int, style: TileStyle = STYLE_QUERY
    ) -> Response:
        """Une tuile d'une image **calculée** entre deux images mesurées (`start`, `end`) qui se suivent : la pluie des deux, déplacée le
        long du mouvement des averses jusqu'à `epoch` (un simple fondu quand aucun mouvement n'est trouvé). Pas une mesure : la réponse
        porte `X-Radar-Computed: 1`."""
        radar = radar_of(request, area)
        if not cfg.radar_computed:
            raise HTTPException(status_code=404, detail="Images calculées coupées.")
        if not (0 <= z <= MAX_ZOOM) or not (0 <= x < 2**z) or not (0 <= y < 2**z):
            raise HTTPException(status_code=404, detail="Tuile hors de la carte.")
        if epoch not in computed_epochs(start, end):
            raise HTTPException(status_code=404, detail="Instant sans image calculée.")

        tiles: TileStore = request.app.state.tiles

        def look() -> tuple[tuple[int, int], tuple[int, int], Path | None, bytes | None] | None:
            epochs = served_epochs(radar)
            if start not in epochs or end not in epochs or epochs.index(end) != epochs.index(start) + 1:
                return None
            stamps = served_stamp(radar, start), served_stamp(radar, end)
            if stamps[0] is None or stamps[1] is None:
                return None
            first, last = (start, stamps[0]), (end, stamps[1])
            folder = tiles.radar_computed_dir(radar.area.slug, first, last)
            path = tiles.tile_path(tiles.style_dir(folder / str(epoch), style), z, x, y) if folder is not None else None
            return first, last, path, tiles.read(path)

        found = await run_in_threadpool(look)
        if found is None:
            raise HTTPException(status_code=404, detail="Ces deux images ne se suivent pas, ou sont déjà purgées.")
        first, last, path, png = found

        def load() -> ComputedPair | None:
            return load_computed_pair(tiles, request.app.state.radar_motions, radar, first, last)

        def draw(held: ComputedPair) -> bytes:
            drawn = draw_computed_tile(held, (epoch - start) / (end - start), z, x, y, style)
            if path is not None:
                tiles.write(path, drawn)
            return drawn

        if png is None:
            queue: PairQueue = request.app.state.radar_computing
            try:
                png = await asyncio.wait_for(asyncio.wrap_future(queue.submit((radar.area.slug, first, last), load, draw)), MAX_WAIT_S)
            except TimeoutError as exc:
                raise HTTPException(status_code=503, detail="Trop d'images calculées demandées à la fois.", headers={"Retry-After": "5"}) from exc
            if png is None:
                raise HTTPException(status_code=404, detail="Image radar inconnue ou déjà purgée.")
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400, immutable", "X-Radar-Computed": "1"},
        )

    @app.get("/v1/forecast", tags=["Compatibilité Open-Meteo"])
    async def proxy_open_meteo_forecast(request: Request) -> JSONResponse:
        """Proxy compatible Open-Meteo `/v1/forecast` avec cache SQLite local.

        Le corps est celui d'Open-Meteo, inchangé. Deux en-têtes disent d'où il vient, pour qu'un client qui exige du frais
        puisse refuser une réponse périmée (servie quand Open-Meteo ne répond plus, jusqu'à `METEO_MAX_STALE_SECONDS`) :
        `X-Cache-Status` (`fresh` ou `stale`) et `X-Cache-Age` (secondes depuis la dernière lecture réussie)."""
        om_collector: OpenMeteoCollector = request.app.state.om_collector
        params = dict(request.query_params)
        if "latitude" not in params or "longitude" not in params:
            raise HTTPException(status_code=422, detail="Les paramètres 'latitude' et 'longitude' sont requis.")
        payload, status = await om_collector.proxy_raw_forecast(params)
        if payload is None:
            raise HTTPException(status_code=503, detail=f"Open-Meteo indisponible ({status.last_error}).")
        return JSONResponse(
            content=payload,
            headers={
                "X-Cache-Status": status.status,
                "X-Cache-Age": str(status.age_seconds or 0),
                "Cache-Control": proxy_cache_control(status, cfg.proxy_forecast_ttl_seconds),
            },
        )

    @app.get("/v1/marine", tags=["Compatibilité Open-Meteo"])
    async def proxy_open_meteo_marine(request: Request, response: Response) -> dict[str, Any]:
        """Proxy compatible Open-Meteo `/v1/marine` (MFWAM vagues, courants, SST) avec cache SQLite local."""
        om_collector: OpenMeteoCollector = request.app.state.om_collector
        params = dict(request.query_params)
        if "latitude" not in params or "longitude" not in params:
            raise HTTPException(status_code=422, detail="Les paramètres 'latitude' et 'longitude' sont requis.")
        payload, status = await om_collector.proxy_raw_marine(params)
        if payload is None:
            raise HTTPException(status_code=503, detail=f"Open-Meteo Marine indisponible ({status.last_error}).")
        response.headers["Cache-Control"] = proxy_cache_control(status, cfg.forecast_ttl_seconds)
        return payload

    return app


app = create_app()
