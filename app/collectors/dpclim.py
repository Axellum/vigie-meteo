"""Relevés quotidiens d'une station Météo-France (`DPClim/v1`) : « hier et les derniers jours à la station la plus proche ».

L'API est **asynchrone** : `commande-station/quotidienne` répond 202 avec un numéro de commande, puis `commande/fichier` répond 204 tant que le
fichier se prépare et 201 avec le CSV quand il est prêt (relevé le 18/11/2026 : prêt à la deuxième interrogation, 1,6 s après). Le CSV a un point-virgule
pour séparateur, la virgule pour décimale, une ligne par jour et une colonne par paramètre suivie de son code qualité (`RR;QRR;...`).

Limites du portail (`API-Doc_DonneesClimatologiques`) : une période d'un an au plus ; hier (J-1) n'est disponible qu'**après 11 h 30 UTC** aujourd'hui, avant
cela le dernier jour est J-2. Les stations fermées gardent leurs archives. Une station sans mesure sur la période donne une erreur 500 à la récupération
du fichier, une station inconnue un 400 à la commande (404 relevé le 18/11/2026 pour un numéro inexistant).

Cache : une entrée par station (`dpclim:<id>`, dans la base SQLite) qui garde les 14 derniers jours jusqu'au dernier jour disponible ; elle est refaite au plus une
fois par jour (quand le dernier jour disponible avance). Une station sans donnée est gardée vide pour la journée, sans réinterroger. Un jour déjà mesuré n'est
jamais effacé par une réponse vide, incomplète ou illisible (une ligne entière aux valeurs vides, elle, est une correction de la source) : tant qu'il est dans les 14 jours, le portail devrait encore le donner, son silence est donc une panne (l'erreur
500 « sans mesure » est aussi celle d'une panne). L'entrée est gardée et la station redemandée au plus une fois par `RETRY_AFTER_S`. Une station devenue muette
perd ses jours un à un, quand ils sortent de la fenêtre. Les commandes sont étalées
(`METEO_DPCLIM_COMMANDS_PER_MINUTE`) pour laisser le quota de 50 requêtes par minute aux autres sources ; une commande qui devrait attendre trop longtemps
est refusée (`BusyError`, la route répond 503).
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import time
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx

from app.cache import CacheStore
from app.config import Settings, redact_secret
from app.models import StationDay

log = logging.getLogger(__name__)

PROVIDER = "meteofrance-dpclim"
SOURCE_MODEL = "meteofrance-dpclim"
ATTRIBUTION = "Source : Météo-France, données climatologiques de base, Licence Ouverte 2.0"
WINDOW_DAYS = 14
AVAILABLE_AFTER_UTC = (11, 30)  # hier n'est disponible qu'à partir de cette heure UTC
POLL_EVERY_S = 1.5
MAX_POLLS = 10
RETRY_AFTER_S = 3600  # après une réponse vide ou illisible : une commande par heure et par station au plus (la durée du cache de Vigie)

# colonne du CSV -> champ de StationDay (les colonnes qualité s'appellent `Q` + le nom)
COLUMNS = {
    "RR": "rain_mm",
    "TN": "tmin_c",
    "TX": "tmax_c",
    "TM": "tmean_c",
    "FFM": "wind_mean_ms",
    "FXI": "gust_ms",
}
# Hors de ces bornes, une valeur ne peut pas être une mesure (repère manquant comme -999, unité changée, `nan`) : elle est inconnue. Elles sont plus
# larges que les records mondiaux (1 825 mm en 24 h à La Réunion, -89 et +57 °C, 113 m/s) pour ne jamais écarter un vrai extrême.
POSSIBLE = {
    "rain_mm": (0.0, 2000.0),
    "tmin_c": (-90.0, 60.0),
    "tmax_c": (-90.0, 60.0),
    "tmean_c": (-90.0, 60.0),
    "wind_mean_ms": (0.0, 120.0),
    "gust_ms": (0.0, 120.0),
}
DOUBTFUL = "2"  # « donnée douteuse en cours de vérification » (descriptif des données quotidiennes de base)


class NoDataError(Exception):
    """La station est inconnue ou n'a rien mesuré sur la période : réponse vide, gardée pour la journée."""


class UpstreamError(Exception):
    """Le portail n'a pas répondu comme attendu."""


class BusyError(Exception):
    """Trop de commandes en attente : réessayer plus tard."""


def last_available_day(now: datetime) -> date:
    """Le dernier jour que le portail peut donner : hier après 11 h 30 UTC, avant-hier avant."""
    now = now.astimezone(UTC)
    cutoff = now.replace(hour=AVAILABLE_AFTER_UTC[0], minute=AVAILABLE_AFTER_UTC[1], second=0, microsecond=0)
    return (now - timedelta(days=1 if now >= cutoff else 2)).date()


def _number(raw: str) -> float | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        return float(raw.replace(",", "."))
    except ValueError:
        return None


def parse_daily_csv(text: str) -> list[StationDay]:
    """Les jours d'un CSV de commande quotidienne, du plus ancien au plus récent. Une valeur au code qualité 2 est écartée et nommée dans `doubtful` ;
    une valeur impossible (`POSSIBLE`) est écartée sans y être nommée : ce n'est pas Météo-France qui la dit douteuse.

    `ValueError` si le texte n'est pas ce fichier (page de maintenance, colonnes renommées) : ce n'est pas une station sans mesure."""
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")), delimiter=";")
    header = {(name or "").strip() for name in reader.fieldnames or ()}
    if "DATE" not in header or not header & COLUMNS.keys():
        raise ValueError("fichier DPClim illisible : colonnes attendues absentes")
    days: list[StationDay] = []
    for row in reader:
        if None in row.values():
            continue  # une ligne coupée avant sa fin : ses champs absents ne sont pas des mesures manquantes
        stamp = (row.get("DATE") or "").strip()
        try:
            day = datetime.strptime(stamp, "%Y%m%d").date()
        except ValueError:
            continue
        values: dict[str, Any] = {}
        doubtful: list[str] = []
        for column, field in COLUMNS.items():
            value = _number(row.get(column) or "")
            if value is not None and (row.get("Q" + column) or "").strip() == DOUBTFUL:
                value = None
                doubtful.append(field)
            low, high = POSSIBLE[field]
            if value is not None and not low <= value <= high:
                log.warning("DPClim : %s impossible (%s) le %s, écartée", column, value, day)
                value = None
            values[field] = value
        days.append(StationDay(date=day, doubtful=doubtful, **values))
    days.sort(key=lambda d: d.date)
    return days


def is_cut(text: str) -> bool:
    """Vrai si la dernière ligne du fichier s'arrête avant sa fin (moins de champs que l'en-tête)."""
    lines = [line for line in text.splitlines() if line.strip()]
    return len(lines) > 1 and lines[-1].count(";") < lines[0].count(";")


class StationDailyCollector:
    """Les relevés quotidiens d'une station, avec un cache par station et par jour."""

    def __init__(self, client: httpx.AsyncClient, cache: CacheStore, settings: Settings) -> None:
        self._client = client
        self._cache = cache
        self._settings = settings
        self._next_at = 0.0
        self._pace_lock = asyncio.Lock()
        self._locks: dict[str, asyncio.Lock] = {}
        self.last_error: str | None = None

    def enabled(self) -> bool:
        key = self._settings.meteofrance_api_key
        return self._settings.dpclim_enabled and key is not None and bool(key.get_secret_value().strip())

    def _headers(self) -> dict[str, str]:
        return {
            "apikey": self._settings.meteofrance_api_key.get_secret_value().strip(),  # type: ignore[union-attr]
            "accept": "*/*",
            "User-Agent": self._settings.user_agent,
        }

    async def _reserve_command_slot(self) -> None:
        """Étale les commandes ; refuse si l'attente dépasse le plafond (le portail n'est pas appelé)."""
        interval = 60.0 / self._settings.dpclim_commands_per_minute
        async with self._pace_lock:
            now = time.monotonic()
            start = max(now, self._next_at)
            if start - now > self._settings.dpclim_max_wait_seconds:
                raise BusyError("trop de commandes DPClim en attente")
            self._next_at = start + interval
        if start > now:
            await asyncio.sleep(start - now)

    async def _get(self, path: str, params: dict[str, str]) -> httpx.Response:
        return await self._client.get(
            f"{self._settings.meteofrance_dpclim_url}{path}",
            params=params,
            headers=self._headers(),
            timeout=self._settings.http_timeout_seconds * 2,
        )

    async def _download(self, station: str, first: date, last: date) -> str:
        """Commande puis récupère le CSV ; `NoDataError` si la station est inconnue ou muette sur la période."""
        await self._reserve_command_slot()
        order = await self._get(
            "/commande-station/quotidienne",
            {
                "id-station": station,
                "date-deb-periode": f"{first.isoformat()}T00:00:00Z",
                "date-fin-periode": f"{last.isoformat()}T23:59:59Z",
            },
        )
        if order.status_code in (400, 404):  # 400 documenté ; 404 relevé le 18/11/2026 pour un numéro qui n'existe pas
            raise NoDataError("station inconnue ou période refusée")
        if order.status_code != 202:
            raise UpstreamError(f"commande refusée ({order.status_code})")
        try:
            order_id = str(order.json()["elaboreProduitAvecDemandeResponse"]["return"])
        except (ValueError, KeyError, TypeError) as exc:
            raise UpstreamError("numéro de commande absent de la réponse") from exc
        for _ in range(MAX_POLLS):
            file = await self._get("/commande/fichier", {"id-cmde": order_id})
            if file.status_code == 201:
                return file.text
            if file.status_code == 204:
                await asyncio.sleep(POLL_EVERY_S)
                continue
            if file.status_code in (404, 410, 500):
                raise NoDataError(f"pas de fichier pour la station ({file.status_code})")
            raise UpstreamError(f"fichier refusé ({file.status_code})")
        raise UpstreamError("commande pas prête après les interrogations prévues")

    async def daily(
        self, station: str, days: int, now: datetime | None = None
    ) -> tuple[list[StationDay], date, datetime | None]:
        """Les `days` derniers jours de la station (au plus `WINDOW_DAYS`), le dernier jour disponible et la date de l'interrogation du portail."""
        now = now or datetime.now(UTC)
        last = last_available_day(now)
        key = f"dpclim:{station}"
        first = last - timedelta(days=WINDOW_DAYS - 1)
        cached = await self._cache.aget_cache(key)
        if cached is not None and cached[0].get("last") == last.isoformat():
            return self._answer(cached, days, last)
        lock = self._locks.setdefault(station, asyncio.Lock())
        async with lock:
            cached = await self._cache.aget_cache(key)  # une autre requête vient peut-être de le remplir
            if cached is not None and cached[0].get("last") == last.isoformat():
                return self._answer(cached, days, last)
            if cached is not None and now.timestamp() < cached[0].get("retry_at", 0.0):
                return self._kept(cached, days, first, last, UpstreamError("station redemandée plus tard"))
            if await self._cache.ais_circuit_open(PROVIDER):
                return self._kept(cached, days, first, last, UpstreamError("circuit ouvert"))
            try:
                text = await self._download(station, first, last)
                rows, cut = parse_daily_csv(text), is_cut(text)
                if cut and not rows:
                    raise ValueError("fichier DPClim coupé avant le premier jour")
                if not rows:
                    raise NoDataError("fichier sans aucun jour")
                known = [StationDay.model_validate(raw) for raw in self._known(cached, first)]
                newest = max(d.date for d in rows)
                rows = sorted({d.date: d for d in [*known, *rows]}.values(), key=lambda d: d.date)  # la nouvelle lecture l'emporte
                if cut or rows[-1].date > newest:  # un fichier incomplet : ses jours sont pris, la suite est redemandée plus tard
                    self.last_error = "jours déjà mesurés absents de la réponse : fichier incomplet"
                    log.warning("DPClim: %s", self.last_error)
                    entry = await self._retry_later(key, cached, first, now, rows)
                    return self._kept(entry, days, first, last, UpstreamError(self.last_error))
            except NoDataError as exc:
                log.info("DPClim: %s", exc)
                if self._known(cached, first):
                    # Le portail devrait encore donner ces jours : c'est une panne. Ni succès, ni échec dans le disjoncteur, commun à
                    # toutes les stations.
                    self.last_error = f"jours déjà mesurés absents de la réponse : {exc}"
                    log.warning("DPClim: %s", self.last_error)
                    cached = await self._retry_later(key, cached, first, now)
                    return self._kept(cached, days, first, last, exc)
                rows = []
            except BusyError:
                raise
            except (httpx.HTTPError, UpstreamError, ValueError) as exc:
                message = redact_secret(str(exc) or type(exc).__name__, self._settings)
                self.last_error = message
                await self._cache.arecord_failure(
                    PROVIDER, message, self._settings.circuit_fail_threshold, self._settings.circuit_cooldown_seconds
                )
                if isinstance(exc, ValueError):  # le fichier a été commandé et livré : ne pas le recommander à chaque requête
                    cached = await self._retry_later(key, cached, first, now)
                return self._kept(cached, days, first, last, exc)
            payload = {"last": last.isoformat(), "days": [d.model_dump(mode="json") for d in rows]}
            stamp = await self._cache.aset_cache(key, PROVIDER, payload)
            await self._cache.arecord_success(PROVIDER)
            self.last_error = None
            return self._answer((payload, stamp), days, last)

    @staticmethod
    def _known(cached: tuple[Any, float] | None, first: date) -> list[dict[str, Any]]:
        """Les jours déjà mesurés qui sont encore dans la fenêtre (à partir de `first`)."""
        return [] if cached is None else [raw for raw in cached[0].get("days", []) if raw["date"] >= first.isoformat()]

    async def _retry_later(
        self, key: str, cached: tuple[Any, float] | None, first: date, now: datetime, rows: list[StationDay] | None = None
    ) -> tuple[Any, float]:
        """Garde les jours connus (ou `rows`), leur date de lecture et l'heure avant laquelle la station n'est pas redemandée, sur disque : pour les
        deux processus. Rend l'entrée à servir : celle de l'autre processus s'il a réussi pendant ce temps."""
        current = await self._cache.aget_cache(key)
        if current is not None and (current[0].get("last") or "") > ("" if cached is None else cached[0].get("last") or ""):
            return current
        cached = current or cached  # sans succès, l'autre processus a pu tout de même ajouter des jours
        payload = {
            "last": None if cached is None else cached[0].get("last"),
            "days": self._known(cached, first) if rows is None else [d.model_dump(mode="json") for d in rows],
            "fetched_at": None if cached is None else cached[0].get("fetched_at", cached[1]),
            "retry_at": now.timestamp() + RETRY_AFTER_S,
        }
        return payload, await self._cache.aset_cache(key, PROVIDER, payload)

    def _kept(
        self, cached: tuple[Any, float] | None, days: int, first: date, last: date, exc: Exception
    ) -> tuple[list[StationDay], date, datetime | None]:
        """Le portail n'a rien donné : les jours connus encore dans la fenêtre (une mesure datée ne périme pas), sinon l'erreur."""
        known = self._known(cached, first)
        if cached is None or not known:
            raise UpstreamError(str(exc) or type(exc).__name__) from exc
        return self._answer(({**cached[0], "days": known}, cached[1]), days, last)

    def _answer(self, entry: tuple[Any, float], days: int, last: date) -> tuple[list[StationDay], date, datetime | None]:
        payload, stamp = entry
        return self._slice(payload, days), last, datetime.fromtimestamp(payload.get("fetched_at") or stamp, tz=UTC)

    @staticmethod
    def _slice(payload: dict[str, Any], days: int) -> list[StationDay]:
        rows = [StationDay.model_validate(raw) for raw in payload.get("days", [])]
        return rows[-days:] if days < len(rows) else rows
