"""Classe de base pour les collecteurs résilients (Cache SQLite + Circuit Breaker)."""

import asyncio
import logging
import time
from datetime import UTC, datetime
from typing import Any, TypeGuard

import httpx

from app.cache import CacheStore
from app.config import Settings, redact_secret
from app.metrics import record_cache_request
from app.models import FreshnessStatus, SourceStatus

log = logging.getLogger(__name__)

FetchResult = tuple[Any | None, SourceStatus]

# Sans cache (`fetch_without_cache`), un disjoncteur sain n'est réécrit dans SQLite qu'au plus une fois par minute et par processus
# (de quoi garder un `last_success_at` récent pour `/v1/health`), pas à chaque réponse.
BREAKER_SUCCESS_HEARTBEAT_S = 60.0


def snap_coord(value: float, step: float = 0.02) -> float:
    """Aligne une coordonnée sur une grille (~2 km) pour partager le cache entre requêtes proches."""
    return round(round(value / step) * step, 4)


# Une demande que la source refuse pour elle-même (coordonnées hors du monde, variable inconnue) : la source va bien.
REFUSED_REQUEST = frozenset({400, 414, 422})


def is_refused_request(exc: Exception) -> TypeGuard[httpx.HTTPStatusError]:
    """Vrai si l'échec vient de la demande, pas de la source : il ne doit pas compter dans le disjoncteur, commun à tous les clients."""
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in REFUSED_REQUEST


def _consume_exception(task: asyncio.Task[FetchResult]) -> None:
    """Lit l'exception d'un appel dont plus personne n'attend la réponse (sinon asyncio la signale sans la relier à rien)."""
    if not task.cancelled() and (exc := task.exception()) is not None:
        log.warning("appel amont en échec sans attente : %s", exc)


class ResilientCollector:
    """Gère les appels HTTP, le cache SQLite WAL et le circuit breaker d'une source."""

    provider_name: str = "base"

    def __init__(self, client: httpx.AsyncClient, cache: CacheStore, settings: Settings) -> None:
        self._client = client
        self._cache = cache
        self._settings = settings
        # Les appels amont en cours, par (clé de cache, adresse) : N requêtes simultanées sur une clé froide = un seul appel.
        self._in_flight: dict[tuple[str, str], asyncio.Task[FetchResult]] = {}
        # Dernière fois (horloge monotone) que ce processus a inscrit un succès dans le disjoncteur sans passer par le cache.
        self._success_recorded_at: float | None = None

    async def fetch_with_cache(
        self,
        cache_key: str,
        url: str,
        ttl_seconds: int,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        breaker: str | None = None,
    ) -> tuple[Any | None, SourceStatus]:
        """Récupère une ressource JSON avec stratégie Stale-While-Revalidate et circuit breaker.

        Retourne `(payload, SourceStatus)` :
        - Si le cache est frais (< `ttl_seconds`), le retourne immédiatement sans appel réseau.
        - Si le circuit breaker est ouvert, retourne le cache expiré (`stale`) si disponible, sinon `None` (`unavailable`).
        - En cas d'échec réseau/HTTP, enregistre la panne et sert le cache `stale` si présent.

        `breaker` nomme un autre disjoncteur que celui de la source : une adresse de secours a le sien, sinon son succès
        effacerait les pannes de l'adresse principale, qui serait réessayée (et attendue) à chaque requête.
        """
        breaker = breaker or self.provider_name
        now_ts = time.time()
        cached = await self._cache.aget_cache(cache_key)
        if cached is not None:
            payload, updated_ts = cached
            age = max(0, int(now_ts - updated_ts))
            if age < ttl_seconds:
                record_cache_request("sqlite_cache", "fresh_hit")
                return payload, self._build_status("fresh", updated_ts, age)

        if await self._cache.ais_circuit_open(breaker):
            return await self._fallback_from_cache(cached, now_ts, breaker=breaker)

        # Une requête déjà partie pour cette clé : on attend sa réponse au lieu de refaire le même appel amont.
        flight_key = (cache_key, url)
        task = self._in_flight.get(flight_key)
        if task is None:
            task = asyncio.create_task(
                self._call_upstream(flight_key, cache_key, url, params, headers, cached, now_ts, breaker)
            )
            task.add_done_callback(_consume_exception)
            self._in_flight[flight_key] = task
        # `shield` : si le client qui a lancé l'appel part (annulation), les autres reçoivent quand même la réponse.
        return await asyncio.shield(task)

    async def fetch_without_cache(
        self,
        flight_key_name: str,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[Any | None, SourceStatus]:
        """Comme `fetch_with_cache`, sans jamais lire ni écrire `cache_entries` : la réponse part de la source à chaque appel.

        Pas de réponse périmée non plus (il n'y a rien à resservir) : une source qui ne répond pas donne `(None, unavailable)`.
        Le disjoncteur reste celui des deux processus (table `circuit_state`) : il est lu à chaque appel, inscrit à chaque échec,
        remis à zéro dès qu'un succès suit un échec, puis au plus une fois par minute et par processus (`BREAKER_SUCCESS_HEARTBEAT_S`).
        `flight_key_name` ne sert qu'à regrouper les appels simultanés identiques en un seul appel amont.
        """
        state = await self._cache.aget_provider_state(self.provider_name)
        if state["circuit_open"]:
            return None, self._unavailable_status(state, state["last_error"])
        flight_key = (f"{flight_key_name}#without-cache", url)
        task = self._in_flight.get(flight_key)
        if task is None:
            task = asyncio.create_task(
                self._call_upstream_without_cache(flight_key, url, params, headers, state["last_error"] is not None)
            )
            task.add_done_callback(_consume_exception)
            self._in_flight[flight_key] = task
        return await asyncio.shield(task)

    async def _call_upstream_without_cache(
        self,
        flight_key: tuple[str, str],
        url: str,
        params: dict[str, Any] | None,
        headers: dict[str, str] | None,
        breaker_has_failures: bool,
    ) -> FetchResult:
        """L'appel amont d'une clé sans cache : la réponse, ou l'échec inscrit dans le disjoncteur."""
        try:
            try:
                data = await self._request_json(url, params, headers)
            except (httpx.HTTPError, ValueError) as exc:
                err_msg = await self._note_failure(self.provider_name, exc)
                state = await self._cache.aget_provider_state(self.provider_name)
                return None, self._unavailable_status(state, err_msg)

            now_mono = time.monotonic()
            heartbeat_due = self._success_recorded_at is None or now_mono - self._success_recorded_at >= BREAKER_SUCCESS_HEARTBEAT_S
            if breaker_has_failures or heartbeat_due:
                await self._cache.arecord_success(self.provider_name)
                self._success_recorded_at = now_mono
            return data, self._build_status("fresh", time.time(), 0)
        finally:
            self._in_flight.pop(flight_key, None)

    async def _note_failure(self, breaker: str, exc: Exception) -> str:
        """Inscrit l'échec dans le disjoncteur, sauf si la demande elle-même était mauvaise ; rend le message à montrer."""
        err_msg = redact_secret(str(exc), self._settings)
        if is_refused_request(exc):
            # Sans les paramètres : ils portent la position demandée.
            log.warning("%s refuse une demande : HTTP %d sur %s", breaker, exc.response.status_code, exc.request.url.path)
        else:
            await self._cache.arecord_failure(
                breaker,
                err_msg,
                self._settings.circuit_fail_threshold,
                self._settings.circuit_cooldown_seconds,
            )
        return err_msg

    async def _request_json(self, url: str, params: dict[str, Any] | None, headers: dict[str, str] | None) -> Any:
        """Un GET JSON vers la source ; lève `httpx.HTTPError` ou `ValueError` en cas d'échec."""
        req_headers = {"User-Agent": self._settings.user_agent}
        if headers:
            req_headers.update(headers)
        response = await self._client.get(
            url,
            params=params,
            headers=req_headers,
            timeout=self._settings.http_timeout_seconds,
        )
        response.raise_for_status()
        return await asyncio.to_thread(response.json)

    def _unavailable_status(self, state: dict[str, Any], last_error: str | None) -> SourceStatus:
        return SourceStatus(
            status="unavailable",
            provider=self.provider_name,
            updated_at=state["last_success_at"],
            age_seconds=None,
            circuit_open=state["circuit_open"],
            last_error=last_error or state["last_error"],
        )

    async def _call_upstream(
        self,
        flight_key: tuple[str, str],
        cache_key: str,
        url: str,
        params: dict[str, Any] | None,
        headers: dict[str, str] | None,
        cached: tuple[Any, float] | None,
        now_ts: float,
        breaker: str,
    ) -> FetchResult:
        """L'appel amont d'une clé (partagé par toutes les requêtes simultanées), rangé en cache ou, en panne, le cache périmé."""
        try:
            try:
                data = await self._request_json(url, params, headers)
            except (httpx.HTTPError, ValueError) as exc:
                err_msg = await self._note_failure(breaker, exc)
                return await self._fallback_from_cache(cached, now_ts, last_error=err_msg, breaker=breaker)

            updated_ts = await self._cache.aset_cache(cache_key, self.provider_name, data)
            await self._cache.arecord_success(breaker)
            record_cache_request("sqlite_cache", "miss")
            return data, self._build_status("fresh", updated_ts, 0)
        finally:
            self._in_flight.pop(flight_key, None)

    async def _fallback_from_cache(
        self,
        cached: tuple[Any, float] | None,
        now_ts: float,
        last_error: str | None = None,
        breaker: str | None = None,
    ) -> tuple[Any | None, SourceStatus]:
        state = await self._cache.aget_provider_state(breaker or self.provider_name)
        err = last_error or state["last_error"]
        if cached is not None:
            payload, updated_ts = cached
            age = max(0, int(now_ts - updated_ts))
            if age <= self._settings.max_stale_seconds:
                record_cache_request("sqlite_cache", "stale_hit")
                return payload, self._build_status(
                    "stale",
                    updated_ts,
                    age,
                    circuit_open=state["circuit_open"],
                    last_error=err,
                )
        record_cache_request("sqlite_cache", "miss")
        return None, SourceStatus(
            status="unavailable",
            provider=self.provider_name,
            updated_at=state["last_success_at"],
            age_seconds=None,
            circuit_open=state["circuit_open"],
            last_error=err,
        )

    def _build_status(
        self,
        status: FreshnessStatus,
        updated_ts: float,
        age_seconds: int,
        circuit_open: bool = False,
        last_error: str | None = None,
    ) -> SourceStatus:
        return SourceStatus(
            status=status,
            provider=self.provider_name,
            updated_at=datetime.fromtimestamp(updated_ts, tz=UTC),
            age_seconds=age_seconds,
            circuit_open=circuit_open,
            last_error=last_error,
        )
