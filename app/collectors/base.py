"""Classe de base pour les collecteurs résilients (Cache SQLite + Circuit Breaker)."""

import asyncio
import logging
import time
from datetime import UTC, datetime
from typing import Any

import httpx

from app.cache import CacheStore
from app.config import Settings, redact_secret
from app.metrics import record_cache_request
from app.models import FreshnessStatus, SourceStatus

log = logging.getLogger(__name__)

FetchResult = tuple[Any | None, SourceStatus]


def snap_coord(value: float, step: float = 0.02) -> float:
    """Aligne une coordonnée sur une grille (~2 km) pour partager le cache entre requêtes proches."""
    return round(round(value / step) * step, 4)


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

    async def fetch_with_cache(
        self,
        cache_key: str,
        url: str,
        ttl_seconds: int,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[Any | None, SourceStatus]:
        """Récupère une ressource JSON avec stratégie Stale-While-Revalidate et circuit breaker.

        Retourne `(payload, SourceStatus)` :
        - Si le cache est frais (< `ttl_seconds`), le retourne immédiatement sans appel réseau.
        - Si le circuit breaker est ouvert, retourne le cache expiré (`stale`) si disponible, sinon `None` (`unavailable`).
        - En cas d'échec réseau/HTTP, enregistre la panne et sert le cache `stale` si présent.
        """
        now_ts = time.time()
        cached = await self._cache.aget_cache(cache_key)
        if cached is not None:
            payload, updated_ts = cached
            age = max(0, int(now_ts - updated_ts))
            if age < ttl_seconds:
                record_cache_request("sqlite_cache", "fresh_hit")
                return payload, self._build_status("fresh", updated_ts, age)

        if await self._cache.ais_circuit_open(self.provider_name):
            return await self._fallback_from_cache(cached, now_ts)

        # Une requête déjà partie pour cette clé : on attend sa réponse au lieu de refaire le même appel amont.
        flight_key = (cache_key, url)
        task = self._in_flight.get(flight_key)
        if task is None:
            task = asyncio.create_task(self._call_upstream(flight_key, cache_key, url, params, headers, cached, now_ts))
            task.add_done_callback(_consume_exception)
            self._in_flight[flight_key] = task
        # `shield` : si le client qui a lancé l'appel part (annulation), les autres reçoivent quand même la réponse.
        return await asyncio.shield(task)

    async def _call_upstream(
        self,
        flight_key: tuple[str, str],
        cache_key: str,
        url: str,
        params: dict[str, Any] | None,
        headers: dict[str, str] | None,
        cached: tuple[Any, float] | None,
        now_ts: float,
    ) -> FetchResult:
        """L'appel amont d'une clé (partagé par toutes les requêtes simultanées), rangé en cache ou, en panne, le cache périmé."""
        try:
            req_headers = {"User-Agent": self._settings.user_agent}
            if headers:
                req_headers.update(headers)

            try:
                response = await self._client.get(
                    url,
                    params=params,
                    headers=req_headers,
                    timeout=self._settings.http_timeout_seconds,
                )
                response.raise_for_status()
                data = await asyncio.to_thread(response.json)
            except (httpx.HTTPError, ValueError) as exc:
                err_msg = redact_secret(str(exc), self._settings)
                await self._cache.arecord_failure(
                    self.provider_name,
                    err_msg,
                    self._settings.circuit_fail_threshold,
                    self._settings.circuit_cooldown_seconds,
                )
                return await self._fallback_from_cache(cached, now_ts, last_error=err_msg)

            updated_ts = await self._cache.aset_cache(cache_key, self.provider_name, data)
            await self._cache.arecord_success(self.provider_name)
            record_cache_request("sqlite_cache", "miss")
            return data, self._build_status("fresh", updated_ts, 0)
        finally:
            self._in_flight.pop(flight_key, None)

    async def _fallback_from_cache(
        self,
        cached: tuple[Any, float] | None,
        now_ts: float,
        last_error: str | None = None,
    ) -> tuple[Any | None, SourceStatus]:
        state = await self._cache.aget_provider_state(self.provider_name)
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
