"""Collecteur officiel Météo-France : pluie dans l'heure PIAF.

Les vigilances et les observations 6 min sont lues par Vigie elle-même (vigie-api) : elles ne passent plus par
cette passerelle (retirées le 16/11/2026).

PIAF est lu **par carte, pas par point** (17/11/2026) : chaque run (toutes les 5 min) est téléchargé une fois, une
requête WCS par échéance pour toute la France (GRIB2, 3,5 Mo chacune), puis chaque point est lu dans la carte gardée
en mémoire. Avant, chaque point coûtait une requête par échéance (~13 à 18) sur un quota de 50/min : Vigie devait se
limiter à 8 points par 5 min. Le coût ne dépend plus du nombre de points.

Protégé par cache SQLite WAL + Circuit Breaker pour absorber les erreurs 429/502
du portail officiel Météo-France sans jamais faire échouer l'API cliente.
"""

import asyncio
import contextlib
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

import httpx
import numpy as np

from app.cache import CacheStore
from app.collectors.base import ResilientCollector, snap_coord
from app.collectors.grib2 import LatLonGrid, decode_latlon_simple
from app.config import Settings, redact_secret
from app.models import (
    RainNowcastBlock,
    RainNowcastSlice,
    SourceStatus,
)
from app.piaf_store import PiafStore, epoch_of

log = logging.getLogger(__name__)


class _MeteoFranceAuthCollector(ResilientCollector):
    """Base commune gérant l'en-tête d'authentification `apikey` WSO2 Météo-France."""

    def _auth_headers(self) -> dict[str, str] | None:
        if self._settings.meteofrance_api_key is None:
            return None
        token = self._settings.meteofrance_api_key.get_secret_value().strip()
        if not token:
            return None
        # WSO2 (Météo-France) rejette avec 401 si Authorization: Bearer est envoyé avec un token apiKey
        return {"apikey": token, "accept": "*/*"}


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


PIAF_SOURCE_MODEL = "meteofrance-piaf"
PIAF_ATTRIBUTION = "Source : Météo-France, prévision immédiate PIAF (portail-api.meteofrance.fr)"
PIAF_STEP_SECONDS = 300
# Au-delà de cet âge un run est dit « stale », même si le portail répond. Un run paraît 10 à 13 min après son heure et toutes les 5 min : celui
# qui est servi a normalement 10 à 20 min, 30 min en laissent manquer deux. C'est aussi l'âge où 18 échéances (+1 h 30) ne couvrent plus l'heure
# qui vient. Ses tranches à venir restent servies : la pluie ne disparaît pas pour un retard.
PIAF_FRESH_RUN_MINUTES = 30
PIAF_FORMAT = "application/wmo-grib"
_PIAF_COVERAGE = "TOTAL_PRECIPITATION_RATE__GROUND_OR_WATER_SURFACE___{run}_PT5M"


def piaf_run_candidates(now: datetime, publish_delay_minutes: int, count: int = 3) -> list[datetime]:
    """Runs PIAF à essayer, du plus récent au plus ancien (un run toutes les 5 min, publié en retard)."""
    ref = now.astimezone(UTC) - timedelta(minutes=publish_delay_minutes)
    ref = ref.replace(minute=ref.minute - ref.minute % 5, second=0, microsecond=0)
    return [ref - timedelta(minutes=5 * i) for i in range(count)]


def piaf_coverage_id(run: datetime) -> str:
    """Identifiant WCS d'un run PIAF (ex: `…___2026-11-16T20.25.00Z_PT5M`)."""
    return _PIAF_COVERAGE.format(run=run.astimezone(UTC).strftime("%Y-%m-%dT%H.%M.%SZ"))


def piaf_mm_5min(value: float) -> float | None:
    """Un cumul PIAF de 5 min lu dans la carte, ou None s'il est absent ou invalide."""
    v = _opt_float(value)
    if v is None or math.isnan(v) or v < 0.0 or v > 500.0:
        return None
    return v


def _has_a_value(run: "PiafRun") -> bool:
    """Vrai si chaque échéance a au moins un cumul lisible : un point sans valeur n'est alors pas une panne de la source."""
    return all(bool(np.any((step.values >= 0.0) & (step.values <= 500.0))) for step in run.steps)


def rain_slice_from_mm_5min(at: datetime, mm_5min: float) -> RainNowcastSlice:
    """Convertit un cumul 5 min en tranche ; seuils identiques au repli AROME 15 min (en mm/h)."""
    mm_h = round(mm_5min * 12.0, 2)
    if mm_h < 0.2:
        level, label = 1, "Temps sec"
    elif mm_h < 1.6:
        level, label = 2, "Pluie faible"
    elif mm_h < 6.0:
        level, label = 3, "Pluie modérée"
    else:
        level, label = 4, "Pluie forte"
    return RainNowcastSlice(time=at, rain_level=level, rain_label=label, rain_mm_h=mm_h)


@dataclass
class PiafRun:
    """Les cartes d'un run PIAF : `steps[k]` = cumul (mm) des 5 min qui finissent à `run + (k+1) x 5 min`."""

    run: datetime
    steps: list[LatLonGrid]
    loaded_at: float = field(default_factory=time.time)

    def point(self, lat: float, lon: float) -> list[float] | None:
        """Les cumuls d'un point, échéance par échéance, ou None s'il est hors de la carte."""
        idx = self.steps[0].index(lat, lon)
        if idx is None:
            return None
        j, i = idx
        return [float(grid.values[j, i]) for grid in self.steps]

    def step_time(self, index: int) -> datetime:
        """Fin des 5 minutes de cumul (UTC) pour l'échéance `index` (0 = +5 min)."""
        return self.run.astimezone(UTC) + timedelta(seconds=PIAF_STEP_SECONDS * (index + 1))

    def is_over(self, now: datetime) -> bool:
        """Vrai si même la dernière échéance est passée : le run ne dit plus rien de la pluie à venir."""
        return not self.steps or self.step_time(len(self.steps) - 1) < now

    def step_for_epoch(self, epoch: int) -> LatLonGrid | None:
        """La grille de l'échéance dont la fin de cumul vaut `epoch` (secondes UNIX UTC), ou None."""
        for index, grid in enumerate(self.steps):
            if int(self.step_time(index).timestamp()) == epoch:
                return grid
        return None


class PiafOutsideError(LookupError):
    """Le point est hors de la carte PIAF (France métropolitaine) : ce n'est pas une panne de la source."""


class PiafValueError(ValueError):
    """La carte n'a pas de valeur lisible en ce point : une panne de la source seulement si une échéance entière est ainsi."""


class _NoPublishedPiafRunError(LookupError):
    """Aucun des runs PIAF candidats plus récents n'est encore publié (400/404 uniquement)."""


class MeteoFranceNowcastCollector(_MeteoFranceAuthCollector):
    """Pluie dans l'heure officielle : PIAF, pas de 5 min, lue dans la carte du dernier run."""

    provider_name = "meteofrance-nowcast"

    def __init__(
        self,
        client: httpx.AsyncClient,
        cache: CacheStore,
        settings: Settings,
        clock: Callable[[], float] | None = None,
    ) -> None:
        super().__init__(client, cache, settings)
        self._run: PiafRun | None = None
        self._readable: tuple[int, bool] | None = None  # le dernier run examiné par `_has_a_value` (son heure, pas la carte)
        self._lock = asyncio.Lock()
        # Un verrou par run lu sur le disque : une carte pèse plus de 100 Mo, les appels simultanés n'en lisent qu'une.
        self._adopt_locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()
        # Serialize GRIB2 decoding across steps to cap peak memory within the container budget.
        self._decode_lock = asyncio.Lock()
        self._refresh: asyncio.Task[None] | None = None
        self._load_failed_at = float("-inf")  # la dernière lecture du portail en échec, d'où qu'elle vienne
        self._custom_clock = clock is not None
        self._clock: Callable[[], float] = clock if clock is not None else time.time
        self._neg_probe: tuple[int, float] | None = None
        # Le run rangé sur disque : les deux processus de la passerelle n'en téléchargent qu'un (voir `app/piaf_store.py`).
        self._store = self._open_store(settings)
        # Appelé avec chaque run nouveau pour ce processus (téléchargé ou relu sur disque) : pré-rendu des tuiles (`app/tile_store.py`).
        self.on_new_run: Callable[[PiafRun], None] | None = None

    def _now_ts(self, now: datetime) -> float:
        return now.timestamp() if self._custom_clock else self._clock()

    def _just_failed(self, now_ts: float) -> bool:
        """Vrai si une lecture vient d'échouer : une carte en mémoire est servie telle quelle, les visiteurs ne multiplient pas les essais."""
        return 0.0 <= now_ts - self._load_failed_at < self._settings.piaf_probe_interval_seconds

    def _notify_new_run(self, run: PiafRun) -> None:
        if run.steps and self.on_new_run is not None:
            try:
                self.on_new_run(run)
            except Exception:  # le pré-rendu des tuiles ne doit jamais coûter la pluie
                log.exception("PIAF : pré-rendu des tuiles non lancé")

    def _commit_run_locked(self, candidate: PiafRun) -> tuple[PiafRun, bool]:
        """Assign `self._run` monotonically while holding `self._lock`: PIAF never moves backwards."""
        current = self._run
        if current is not None:
            cur_ep = epoch_of(current.run)
            cand_ep = epoch_of(candidate.run)
            if cand_ep < cur_ep:
                return current, False
            if cand_ep == cur_ep:
                if candidate.loaded_at > current.loaded_at:
                    current.loaded_at = candidate.loaded_at
                return current, False
        self._run = candidate
        return candidate, True

    async def _shared_negative_probe(self) -> tuple[int, float] | None:
        disk_neg = await asyncio.to_thread(self._store.negative_probe) if self._store is not None else None
        if disk_neg is not None and (self._neg_probe is None or disk_neg[1] >= self._neg_probe[1]):
            self._neg_probe = disk_neg
        return self._neg_probe

    async def _record_negative_probe(self, candidate: datetime, now_ts: float) -> None:
        cand_ep = epoch_of(candidate)
        self._neg_probe = (cand_ep, now_ts)
        if self._store is not None:
            await asyncio.to_thread(self._store.record_negative_probe, cand_ep, now_ts)

    def _has_fresh_negative_probe(
        self,
        neg: tuple[int, float] | None,
        current: PiafRun | None,
        now: datetime,
        now_ts: float,
    ) -> bool:
        if neg is None:
            return False
        latest_candidate = piaf_run_candidates(now, self._settings.piaf_publish_delay_minutes, count=1)[0]
        if neg[0] < epoch_of(latest_candidate):
            return False
        interval = self._probe_interval_seconds(current, now, now_ts)
        return 0.0 <= (now_ts - neg[1]) < interval

    def enabled(self) -> bool:
        """Vrai si la clé Météo-France est configurée pour PIAF."""
        return self._auth_headers() is not None

    def _probe_interval_seconds(self, current: PiafRun | None, now: datetime, now_ts: float) -> float:
        """Cadence de vérification : rapide pendant la fenêtre de publication attendue, lente (`piaf_ttl_seconds`) sinon."""
        if current is None:
            return 0.0
        latest_candidate = piaf_run_candidates(now, self._settings.piaf_publish_delay_minutes, count=1)[0]
        if latest_candidate <= current.run:
            return float(self._settings.piaf_ttl_seconds)
        expected_at = (latest_candidate + timedelta(minutes=self._settings.piaf_publish_delay_minutes)).timestamp()
        since_expected = now_ts - expected_at
        if 0.0 <= since_expected <= self._settings.piaf_probe_window_seconds:
            return float(self._settings.piaf_probe_interval_seconds)
        return float(self._settings.piaf_ttl_seconds)

    def _is_refresh_due(
        self,
        current: PiafRun | None,
        now: datetime,
        now_ts: float,
        neg: tuple[int, float] | None = None,
    ) -> bool:
        """Vrai s'il n'y a aucun run en mémoire ou si le dernier contrôle est assez ancien pour sonder un nouveau run."""
        if self._has_fresh_negative_probe(neg, current, now, now_ts):
            return False
        if current is None:
            return True
        interval = self._probe_interval_seconds(current, now, now_ts)
        return (now_ts - current.loaded_at) >= interval

    async def _adopt_newer_from_disk(self, current: PiafRun | None) -> PiafRun | None:
        """Adopte sans réseau un run strictement plus récent déjà écrit sur disque par l'autre processus."""
        if self._store is None:
            return None
        newest = await asyncio.to_thread(self._store.newest)
        if newest is None:
            return None
        epoch, checked = newest
        if current is not None and epoch == epoch_of(current.run):
            async with self._lock:
                if self._run is not None and epoch == epoch_of(self._run.run) and checked > self._run.loaded_at:
                    self._run.loaded_at = checked
            return None
        if current is not None and epoch < epoch_of(current.run):
            return None
        lock = self._adopt_locks.setdefault(epoch, asyncio.Lock())
        async with lock:
            if self._run is not None and epoch <= epoch_of(self._run.run):
                return None  # un autre appel l'a adopté pendant l'attente : il est dans `self._run`
            loaded = await asyncio.to_thread(self._store.load, epoch, self._settings.piaf_steps)
            if loaded is None:
                return None
            steps, checked = loaded
            candidate = PiafRun(run=datetime.fromtimestamp(epoch, tz=UTC), steps=steps, loaded_at=checked)
            async with self._lock:
                committed, is_new = self._commit_run_locked(candidate)
        if is_new:
            self._notify_new_run(committed)
            return committed
        return None

    async def poll_once(self, now: datetime | None = None) -> bool:
        """Un passage de la tâche de fond : adopte le disque si plus récent, sinon sonde quand la fenêtre de publication est due.

        Retourne vrai si un nouveau run a été chargé (téléchargé ou repris du disque). Un 404 d'attente sur un run non publié
        ne compte pas comme un échec de circuit breaker tant qu'un run précédent reste disponible.
        """
        headers = self._auth_headers()
        if headers is None or await self._cache.ais_circuit_open(self.provider_name):
            return False
        ref_now = now or datetime.fromtimestamp(self._clock(), tz=UTC)
        now_ts = self._now_ts(ref_now)
        before = self.current_run()
        adopted = await self._adopt_newer_from_disk(before)
        if adopted is not None:
            await self._cache.arecord_success(self.provider_name)
            return True
        current = self.current_run()
        neg = await self._shared_negative_probe()
        if not self._is_refresh_due(current, ref_now, now_ts, neg):
            return False
        try:
            loaded = await self._load(headers, ref_now, seen=current)
        except _NoPublishedPiafRunError as exc:
            if current is not None:
                return False
            err_msg = redact_secret(str(exc), self._settings)
            await self._cache.arecord_failure(
                self.provider_name,
                err_msg,
                self._settings.circuit_fail_threshold,
                self._settings.circuit_cooldown_seconds,
            )
            log.warning("sondage PIAF en échec : %s", err_msg)
            return False
        except (httpx.HTTPError, ValueError) as exc:
            err_msg = redact_secret(str(exc), self._settings)
            await self._cache.arecord_failure(
                self.provider_name,
                err_msg,
                self._settings.circuit_fail_threshold,
                self._settings.circuit_cooldown_seconds,
            )
            log.warning("sondage PIAF en échec : %s", err_msg)
            return False
        return current is None or epoch_of(loaded.run) > epoch_of(current.run)

    async def run_forever(self) -> None:
        """Tâche de fond : vérifie la fenêtre de publication toutes les <= 15 s (aucune requête réseau hors créneau dû)."""
        sleep_s = min(15, self._settings.piaf_probe_interval_seconds)
        while True:
            try:
                await self.poll_once()
            except Exception as exc:  # base occupée, disque plein, carte illisible : la tâche de fond doit survivre et réessayer
                message = redact_secret(str(exc) or type(exc).__name__, self._settings)
                log.warning("sondage PIAF interrompu : %s", message)
                with contextlib.suppress(Exception):  # compté : une carte illisible ne doit pas être redemandée quatre fois par minute
                    await self._cache.arecord_failure(
                        self.provider_name,
                        message,
                        self._settings.circuit_fail_threshold,
                        self._settings.circuit_cooldown_seconds,
                    )
            await asyncio.sleep(sleep_s)

    @staticmethod
    def _open_store(settings: Settings) -> PiafStore | None:
        if settings.db_path == ":memory:":
            return None
        directory = Path(settings.piaf_dir) if settings.piaf_dir else Path(settings.db_path).resolve().parent / "piaf"
        return PiafStore(directory, keep_runs=settings.piaf_keep_runs)

    def current_run(self) -> PiafRun | None:
        """Le run PIAF actuellement en mémoire (sans requête réseau), ou None s'il n'est pas encore chargé."""
        if self._run is None or not self._run.steps:
            return None
        return self._run

    async def ensure_run(
        self,
        now: datetime | None = None,
        *,
        required_epoch: int | None = None,
    ) -> PiafRun | None:
        """Le run à servir (voir `_usable_run`), ou None si toutes ses échéances sont passées : quand le portail ne publie plus,
        chaque contrôle rajeunit `loaded_at`, et le même run serait sinon servi des heures."""
        ref_now = now or datetime.fromtimestamp(self._clock(), tz=UTC)
        run = await self._usable_run(ref_now, required_epoch)
        return None if run is None or run.is_over(ref_now) else run

    async def _usable_run(self, ref_now: datetime, required_epoch: int | None) -> PiafRun | None:
        """Retourne un run PIAF prêt à servir les frames/tuiles, en le chargeant à la demande si nécessaire.

        - Sans run en mémoire : charge le dernier run publié (si la clé API est configurée et le circuit fermé).
        - Avec un run périmé (`age >= piaf_ttl_seconds`) : rafraîchit en tâche de fond sous
          `piaf_grid_max_stale_seconds`, ou de façon bloquante au-delà (comme `_current_run`).
        - Avec `required_epoch` aligné sur 5 min et postérieur à la dernière échéance du run en mémoire
          (second worker uvicorn en retard sur le premier) : attend le chargement d'un run plus récent via `_load`
          (verrouillé, donc coalescé entre requêtes de tuiles concurrentes).

        Ne lève jamais : retourne le run en mémoire encore utilisable, ou None en cas d'indisponibilité.
        """
        now_ts = self._now_ts(ref_now)
        current = self.current_run()
        adopted = await self._adopt_newer_from_disk(current)
        current = adopted or self.current_run()  # un autre appel a pu l'adopter pendant l'attente
        age = (now_ts - current.loaded_at) if current is not None else None
        neg = await self._shared_negative_probe()

        needs_newer_epoch = False
        if (
            current is not None
            and required_epoch is not None
            and not self._just_failed(now_ts)
            and required_epoch % PIAF_STEP_SECONDS == 0
            and current.step_for_epoch(required_epoch) is None
        ):
            last_epoch = int(current.step_time(len(current.steps) - 1).timestamp())
            max_plausible = int(
                (ref_now + timedelta(seconds=self._settings.piaf_steps * PIAF_STEP_SECONDS)).timestamp()
            )
            if last_epoch < required_epoch <= max_plausible and not self._has_fresh_negative_probe(
                neg, current, ref_now, now_ts
            ):
                needs_newer_epoch = True

        # Cas rapide : un run frais est déjà en mémoire et couvre la demande.
        if current is not None and not self._is_refresh_due(current, ref_now, now_ts, neg) and not needs_newer_epoch:
            return current

        fallback = (
            current
            if current is not None and age is not None and age < self._settings.piaf_grid_max_stale_seconds
            else None
        )

        headers = self._auth_headers()
        if headers is None or await self._cache.ais_circuit_open(self.provider_name):
            return fallback

        try:
            if needs_newer_epoch:
                loaded = await self._load(headers, ref_now, seen=current)
            else:
                loaded = await self._current_run(headers, ref_now)
        except _NoPublishedPiafRunError as exc:
            if current is not None:
                return fallback
            err_msg = redact_secret(str(exc), self._settings)
            await self._cache.arecord_failure(
                self.provider_name,
                err_msg,
                self._settings.circuit_fail_threshold,
                self._settings.circuit_cooldown_seconds,
            )
            log.warning("chargement PIAF à la demande en échec : %s", err_msg)
            return fallback
        except (httpx.HTTPError, ValueError) as exc:
            err_msg = redact_secret(str(exc), self._settings)
            await self._cache.arecord_failure(
                self.provider_name,
                err_msg,
                self._settings.circuit_fail_threshold,
                self._settings.circuit_cooldown_seconds,
            )
            log.warning("chargement PIAF à la demande en échec : %s", err_msg)
            return fallback

        return loaded if loaded.steps else fallback

    async def get_rain_nowcast(
        self,
        lat: float,
        lon: float,
        now: datetime | None = None,
    ) -> tuple[RainNowcastBlock, SourceStatus]:
        """Récupère les tranches de pluie 5 min pour un point GPS aligné sur la grille PIAF (0,01°)."""
        headers = self._auth_headers()
        if headers is None:
            status = SourceStatus(status="not_configured", provider=self.provider_name)
            return RainNowcastBlock(status="not_configured", slices=[]), status

        s_lat = snap_coord(lat, step=0.01)
        s_lon = snap_coord(lon, step=0.01)
        cache_key = f"mf:piaf:{s_lat}:{s_lon}"
        now_ts = time.time()
        ref_now = now or datetime.now(tz=UTC)
        cached = await self._cache.aget_cache(cache_key)
        if cached is not None and not self._still_ahead(cached[0], ref_now):
            cached = None  # ses tranches sont toutes passées : ni pluie à venir, ni repli en cas de panne
        if cached is not None:
            payload, updated_ts = cached
            age = max(0, int(now_ts - updated_ts))
            if age < self._settings.piaf_ttl_seconds:
                return self._block(payload, self._build_status("fresh", updated_ts, age), ref_now)

        if await self._cache.ais_circuit_open(self.provider_name):
            return await self._rain_without_the_portal(cached, now_ts, ref_now, s_lat, s_lon)

        try:
            piaf = await self._current_run(headers, ref_now)
            if piaf.is_over(ref_now):  # le portail répond, mais ne publie plus : ni panne à compter, ni pluie à annoncer
                stale = await self._fallback_from_cache(cached, now_ts, last_error="aucun run PIAF récent")
                return self._block(*stale, ref_now)
            slices = self._slices(piaf, s_lat, s_lon)
        except PiafOutsideError:
            status = SourceStatus(status="unavailable", provider=self.provider_name, last_error="hors de la zone PIAF")
            return RainNowcastBlock(status="unavailable", slices=[]), status
        except (httpx.HTTPError, ValueError) as exc:
            err_msg = redact_secret(str(exc), self._settings)
            if not isinstance(exc, PiafValueError) or not await self._has_a_value(piaf):
                await self._cache.arecord_failure(
                    self.provider_name,
                    err_msg,
                    self._settings.circuit_fail_threshold,
                    self._settings.circuit_cooldown_seconds,
                )
            payload, status = await self._fallback_from_cache(cached, now_ts, last_error=err_msg)
            return self._block(payload, status, ref_now)

        payload = [s.model_dump(mode="json") for s in slices]
        updated_ts = await self._cache.aset_cache(cache_key, self.provider_name, payload)
        # Pas de succès compté ici : une carte servie de la mémoire ne dit rien du portail (voir `_load`).
        return self._block(payload, self._build_status("fresh", updated_ts, 0), ref_now)

    async def _has_a_value(self, run: PiafRun) -> bool:
        """`_has_a_value`, calculé une seule fois par carte."""
        known, epoch = self._readable, epoch_of(run.run)
        if known is None or known[0] != epoch:
            known = self._readable = (epoch, await asyncio.to_thread(_has_a_value, run))
        return known[1]

    async def _rain_without_the_portal(
        self, cached: tuple[Any, float] | None, now_ts: float, now: datetime, lat: float, lon: float
    ) -> tuple[RainNowcastBlock, SourceStatus]:
        """Disjoncteur ouvert : la carte déjà lue (mémoire ou disque) si elle est encore bonne, sinon la réponse gardée.

        Rien n'est demandé au portail : aucun échec n'est compté (il prolongerait la pause) et la réponse, dite « stale » à
        l'heure du dernier contrôle de la carte, n'est pas rangée comme neuve.
        """
        piaf = await self._adopt_newer_from_disk(self.current_run()) or self.current_run()
        if piaf is not None and not piaf.is_over(now):
            age = self._now_ts(now) - piaf.loaded_at
            if age < self._settings.piaf_grid_max_stale_seconds:
                try:
                    payload = [s.model_dump(mode="json") for s in self._slices(piaf, lat, lon)]
                except PiafOutsideError:
                    status = SourceStatus(status="unavailable", provider=self.provider_name, last_error="hors de la zone PIAF")
                    return RainNowcastBlock(status="unavailable", slices=[]), status
                except PiafValueError as exc:
                    return self._block(*await self._fallback_from_cache(cached, now_ts, last_error=str(exc)), now)
                state = await self._cache.aget_provider_state(self.provider_name)
                status = self._build_status(
                    "stale", piaf.loaded_at, max(0, int(age)), circuit_open=True, last_error=state["last_error"]
                )
                return self._block(payload, status, now)
        return self._block(*await self._fallback_from_cache(cached, now_ts), now)

    @staticmethod
    def _still_ahead(payload: Any, now: datetime) -> bool:
        """Vrai si la dernière tranche gardée finit après `now`."""
        return isinstance(payload, list) and bool(payload) and RainNowcastSlice.model_validate(payload[-1]).time >= now

    def _too_old(self, run: datetime, now: datetime) -> bool:
        """Vrai si ce run est trop vieux pour être dit « fresh », même si le portail répond et n'a rien de plus récent."""
        return now - run > timedelta(minutes=max(PIAF_FRESH_RUN_MINUTES, self._settings.piaf_publish_delay_minutes + 20))

    async def latest_run_too_old(self, now: datetime) -> bool:
        """Vrai si le dernier run connu (en mémoire ou rangé par l'autre processus) est trop vieux ; faux sans run connu."""
        known = [] if self._run is None else [epoch_of(self._run.run)]
        if self._store is not None and (newest := await asyncio.to_thread(self._store.newest)) is not None:
            known.append(newest[0])
        return bool(known) and self._too_old(datetime.fromtimestamp(max(known), tz=UTC), now)

    def _block(self, payload: Any, status: SourceStatus, now: datetime) -> tuple[RainNowcastBlock, SourceStatus]:
        slices = [RainNowcastSlice.model_validate(item) for item in payload] if isinstance(payload, list) else []
        run = slices[0].time - timedelta(seconds=PIAF_STEP_SECONDS) if slices else None
        if run is not None and status.status == "fresh" and self._too_old(run, now):
            status = status.model_copy(update={"status": "stale", "last_error": f"aucun run PIAF depuis celui de {run:%H:%M} UTC"})
        return RainNowcastBlock(
            status=status.status,
            slices=slices,
            updated_at=status.updated_at,
            run=run,
            source_model=PIAF_SOURCE_MODEL if slices else None,
        ), status

    @staticmethod
    def _slices(piaf: PiafRun, lat: float, lon: float) -> list[RainNowcastSlice]:
        values = piaf.point(lat, lon)
        if values is None:
            raise PiafOutsideError(f"({lat}, {lon}) hors de la carte PIAF")
        slices: list[RainNowcastSlice] = []
        for k, raw in enumerate(values, start=1):
            mm = piaf_mm_5min(raw)
            if mm is None:
                raise PiafValueError(f"valeur PIAF illisible pour le run {piaf_coverage_id(piaf.run)}")
            slices.append(rain_slice_from_mm_5min(piaf.run + timedelta(seconds=PIAF_STEP_SECONDS * k), mm))
        return slices

    async def _current_run(self, headers: dict[str, str], now: datetime) -> PiafRun:
        """La carte à servir : celle en mémoire si elle est récente, sinon celle du dernier run publié.

        Une carte de moins de `piaf_ttl_seconds` (depuis son chargement) est servie telle quelle. Plus vieille mais de
        moins de `piaf_grid_max_stale_seconds`, elle est servie pendant qu'un run plus récent se télécharge en tâche
        de fond. Sans carte, ou trop vieille, la requête attend le téléchargement.
        """
        current = self._run
        if current is not None:
            now_ts = self._now_ts(now)
            age = now_ts - current.loaded_at
            neg = await self._shared_negative_probe()
            if not self._is_refresh_due(current, now, now_ts, neg):
                return current
            if age < self._settings.piaf_grid_max_stale_seconds:
                if self._just_failed(now_ts):
                    return current
                if self._refresh is None or self._refresh.done():
                    self._refresh = asyncio.create_task(self._refresh_quietly(headers, now))
                return current
        try:
            return await self._load(headers, now, seen=current)
        except _NoPublishedPiafRunError as exc:
            if current is not None and (self._now_ts(now) - current.loaded_at) < self._settings.piaf_grid_max_stale_seconds:
                return current
            raise ValueError(str(exc)) from None

    async def _refresh_quietly(self, headers: dict[str, str], now: datetime) -> None:
        try:
            await self._load(headers, now, seen=self._run)
        except _NoPublishedPiafRunError:
            return
        except Exception as exc:  # personne n'attend cette tâche : une erreur qui en sortirait ne serait dite nulle part
            log.warning("rafraîchissement PIAF en échec : %s", redact_secret(str(exc) or type(exc).__name__, self._settings))

    async def _load(self, headers: dict[str, str], now: datetime, seen: PiafRun | None) -> PiafRun:
        """Le dernier run publié : relu sur disque si l'autre processus l'a déjà téléchargé, sinon téléchargé (une requête
        par échéance), une seule fois à la fois dans ce processus et entre les deux processus. Un run nouveau pour ce
        processus est passé à `on_new_run` (pré-rendu des tuiles)."""
        try:
            run, is_new = await self._load_locked(headers, now, seen)
        except _NoPublishedPiafRunError:
            raise  # le portail répond : pas encore publié n'est pas une panne
        except Exception:
            self._load_failed_at = self._now_ts(now)
            raise
        if is_new:
            self._notify_new_run(run)
            await self._cache.arecord_success(self.provider_name)
        return run

    async def _load_locked(self, headers: dict[str, str], now: datetime, seen: PiafRun | None) -> tuple[PiafRun, bool]:
        async with self._lock:
            if self._run is not None and (seen is None or epoch_of(self._run.run) > epoch_of(seen.run)):
                return self._run, False  # un run plus récent a été adopté pendant l'attente du verrou
            if self._store is None:
                return await self._download_latest(headers, now)
            async with self._store.exclusive() as locked:
                now_ts = self._now_ts(now)
                shared, adopted_new = await self._adopt_from_disk_locked()
                if adopted_new and shared is not None:
                    return shared, True
                neg = await self._shared_negative_probe()
                if shared is not None and self._has_fresh_negative_probe(neg, shared, now, now_ts):
                    return shared, False
                effective_interval = self._probe_interval_seconds(shared, now, now_ts)
                if shared is not None and 0.0 <= (now_ts - shared.loaded_at) < effective_interval:
                    # Only skip when the latest candidate was already covered or negatively probed; if time crossed
                    # into a brand-new 5-minute candidate that was never probed yet, allow probing it once.
                    latest_cand = piaf_run_candidates(now, self._settings.piaf_publish_delay_minutes, count=1)[0]
                    if epoch_of(latest_cand) <= epoch_of(shared.run) or self._has_fresh_negative_probe(
                        neg, shared, now, now_ts
                    ):
                        return shared, False
                if not locked and self._run is not None:
                    return self._run, False
                run, downloaded_new = await self._download_latest(headers, now)
                checked_arg = now_ts if self._custom_clock else None
                try:
                    if downloaded_new:
                        checked = await asyncio.to_thread(self._store.save, run.run, run.steps, checked_arg)
                        await asyncio.to_thread(self._store.purge)
                    else:
                        checked = await asyncio.to_thread(self._store.touch, epoch_of(run.run), checked_arg)
                    if checked is not None:
                        run.loaded_at = checked
                except OSError as exc:  # disque plein ou illisible : ce processus sert son run, l'autre téléchargera le sien
                    log.warning("PIAF : run non rangé sur disque : %s", exc)
                return run, downloaded_new

    async def _adopt_from_disk_locked(self) -> tuple[PiafRun | None, bool]:
        """Synchronise `self._run` avec le disque alors que `self._lock` est déjà tenu ; retourne `(self._run, is_new)`."""
        assert self._store is not None
        newest = await asyncio.to_thread(self._store.newest)
        if newest is None:
            return self._run, False
        epoch, checked = newest
        if self._run is not None and epoch < epoch_of(self._run.run):
            return self._run, False
        if self._run is not None and epoch == epoch_of(self._run.run):
            if checked > self._run.loaded_at:
                self._run.loaded_at = checked
            return self._run, False
        loaded = await asyncio.to_thread(self._store.load, epoch, self._settings.piaf_steps)
        if loaded is None:
            return self._run, False
        steps, checked = loaded
        candidate = PiafRun(run=datetime.fromtimestamp(epoch, tz=UTC), steps=steps, loaded_at=checked)
        return self._commit_run_locked(candidate)

    async def _download_latest(self, headers: dict[str, str], now: datetime) -> tuple[PiafRun, bool]:
        now_ts = self._now_ts(now)
        run, first = await self._first_step(headers, now, now_ts)
        if self._run is not None and epoch_of(run) <= epoch_of(self._run.run):
            self._run.loaded_at = max(self._run.loaded_at, now_ts)
            return self._run, False
        sem = asyncio.Semaphore(self._settings.piaf_concurrency)

        async def step(seconds: int) -> LatLonGrid:
            async with sem:
                resp = await self._get_step(run, seconds, headers)
                resp.raise_for_status()
                async with self._decode_lock:
                    return await asyncio.to_thread(decode_latlon_simple, resp.content)

        seconds = [PIAF_STEP_SECONDS * i for i in range(2, self._settings.piaf_steps + 1)]
        try:
            async with asyncio.TaskGroup() as group:  # la première échéance qui échoue arrête les autres : pas de requêtes perdues
                tasks = [group.create_task(step(s)) for s in seconds]
        except ExceptionGroup as errors:
            raise errors.exceptions[0] from None
        rest = [task.result() for task in tasks]
        grids = [first, *rest]
        shape = first.values.shape
        if any(g.values.shape != shape or g.lat0 != first.lat0 or g.lon0 != first.lon0 for g in grids):
            raise ValueError(f"cartes PIAF de géométries différentes dans le run {piaf_coverage_id(run)}")
        self._neg_probe = None
        return self._commit_run_locked(PiafRun(run=run, steps=grids, loaded_at=now_ts))

    async def _first_step(self, headers: dict[str, str], now: datetime, now_ts: float) -> tuple[datetime, LatLonGrid]:
        """Le dernier run publié et sa première échéance (sans le catalogue de 2 Mo)."""
        candidates = piaf_run_candidates(now, self._settings.piaf_publish_delay_minutes)
        newest_tried: datetime | None = None
        for candidate in candidates:
            if self._run is not None and candidate <= self._run.run:
                if newest_tried is not None:
                    await self._record_negative_probe(newest_tried, now_ts)
                return self._run.run, self._run.steps[0]  # rien de plus récent que la carte en mémoire
            if newest_tried is None:
                newest_tried = candidate
            resp = await self._get_step(candidate, PIAF_STEP_SECONDS, headers)
            if resp.status_code in (400, 404):
                continue  # run pas encore publié (ou déjà retiré) : essayer le précédent
            resp.raise_for_status()
            async with self._decode_lock:
                grid = await asyncio.to_thread(decode_latlon_simple, resp.content)
            return candidate, grid
        if newest_tried is not None:
            await self._record_negative_probe(newest_tried, now_ts)
            if self._run is not None:
                self._run.loaded_at = max(self._run.loaded_at, now_ts)
                if self._store is not None:
                    checked_arg = now_ts if self._custom_clock else None
                    await asyncio.to_thread(self._store.touch, epoch_of(self._run.run), checked_arg)
        raise _NoPublishedPiafRunError("aucun run PIAF publié parmi les candidats")

    async def _get_step(self, run: datetime, step_seconds: int, headers: dict[str, str]) -> httpx.Response:
        params = [
            ("service", "WCS"),
            ("version", "2.0.1"),
            ("coverageid", piaf_coverage_id(run)),
            ("subset", f"time({step_seconds})"),
            ("format", PIAF_FORMAT),
        ]
        req_headers = {"User-Agent": self._settings.user_agent, **headers}
        return await self._client.get(
            self._settings.meteofrance_piaf_url,
            params=params,
            headers=req_headers,
            timeout=self._settings.http_timeout_seconds,
        )
