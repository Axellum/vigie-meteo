"""Cache persistant SQLite WAL et Circuit Breaker par fournisseur.

Permet le mode *Stale-While-Revalidate* : si un fournisseur amont (ex: Météo-France)
renvoie une erreur 429/502 ou expire, l'API continue de servir la dernière donnée
valide connue en l'indiquant explicitement (`status: "stale"`).
"""

import asyncio
import contextlib
import json
import random
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PRAGMAS = (
    "busy_timeout=5000",
    "cache_size=-16384",
    "mmap_size=268435456",
    "temp_store=MEMORY",
)


class CacheStore:
    """Stockage clé/valeur JSON + état des circuit breakers sur SQLite WAL."""

    # Les réponses prêtes expirées sont supprimées au plus une fois par minute (à l'écriture d'une autre).
    READY_PURGE_EVERY_S = 60.0

    def __init__(self, db_path: str, clock: Callable[[], float] | None = None) -> None:
        self._db_path = db_path
        self._clock: Callable[[], float] = clock if clock is not None else (lambda: time.time())
        self._lock = threading.Lock()
        self._ready_purged_at = 0.0
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, timeout=10.0, check_same_thread=False)
        try:
            self._conn.row_factory = sqlite3.Row
            self._init_schema()
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                self._conn.close()
            raise

    def _init_schema(self) -> None:
        with self._lock:
            for attempt in range(10):
                try:
                    # Configure busy_timeout before switching to WAL so concurrent startup connections wait instead of failing immediately.
                    self._conn.execute("PRAGMA busy_timeout=5000;")
                    self._conn.execute("PRAGMA journal_mode=WAL;")
                    self._conn.execute("PRAGMA synchronous=NORMAL;")
                    # Réglages par connexion (donc par processus) : 16 Mo de cache de pages, fichier projeté en mémoire jusqu'à 256 Mo
                    # (une réponse « hourly » pèse ~145 Ko), tris et index temporaires en mémoire, attente d'un verrou tenu par l'autre processus.
                    for pragma in PRAGMAS:
                        self._conn.execute(f"PRAGMA {pragma};")
                    self._conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS cache_entries (
                            cache_key TEXT PRIMARY KEY,
                            provider TEXT NOT NULL,
                            payload_json TEXT NOT NULL,
                            updated_at_ts REAL NOT NULL
                        )
                        """
                    )
                    # Réponses prêtes (`/v1/weather`, `/v1/compact`) : les octets JSON envoyés, servis tels quels jusqu'à `expires_at_ts`.
                    self._conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS ready_responses (
                            cache_key TEXT PRIMARY KEY,
                            body BLOB NOT NULL,
                            expires_at_ts REAL NOT NULL
                        )
                        """
                    )
                    self._conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS circuit_state (
                            provider TEXT PRIMARY KEY,
                            fail_count INTEGER NOT NULL DEFAULT 0,
                            open_until_ts REAL NOT NULL DEFAULT 0,
                            last_success_ts REAL,
                            last_error TEXT
                        )
                        """
                    )
                    self._conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_cache_entries_updated_at_provider "
                        "ON cache_entries (updated_at_ts, provider)"
                    )
                    self._conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_ready_responses_expires_at "
                        "ON ready_responses (expires_at_ts)"
                    )
                    self._conn.commit()
                    return
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if attempt == 9 or ("locked" not in msg and "busy" not in msg):
                        raise
                    with contextlib.suppress(sqlite3.Error):
                        self._conn.rollback()
                time.sleep(random.uniform(0.01, 0.05))

    def close(self) -> None:
        """Ferme proprement la connexion SQLite."""
        with self._lock:
            self._conn.close()

    def ping(self) -> bool:
        """Vérifie que la base SQLite répond."""
        try:
            with self._lock:
                self._conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def get_cache(self, cache_key: str) -> tuple[Any, float] | None:
        """Retourne `(payload, updated_at_ts)` si la clé existe en cache, sinon `None`."""
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json, updated_at_ts FROM cache_entries WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["payload_json"]), float(row["updated_at_ts"])

    # Chaque écriture ci-dessous tient dans `with self._conn` : validée si tout passe, annulée sinon. Une transaction laissée ouverte
    # par une écriture refusée (base occupée, disque plein) figerait les lectures de ce processus à l'état d'alors.

    def set_cache(self, cache_key: str, provider: str, payload: Any) -> float:
        """Enregistre ou met à jour une entrée en cache et retourne son horodatage UNIX."""
        now_ts = self._clock()
        serialized = json.dumps(payload, ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO cache_entries (cache_key, provider, payload_json, updated_at_ts)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    provider = excluded.provider,
                    payload_json = excluded.payload_json,
                    updated_at_ts = excluded.updated_at_ts
                """,
                (cache_key, provider, serialized, now_ts),
            )
        return now_ts

    def delete_cache(self, cache_key: str) -> None:
        """Oublie une entrée que la source vient de démentir ; sans effet si elle est absente."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (cache_key,))

    def get_ready(self, cache_key: str, now_ts: float | None = None) -> tuple[bytes, float] | None:
        """Les octets d'une réponse prête et leur fin de validité, ou None si absente ou expirée."""
        now_ts = self._clock() if now_ts is None else now_ts
        with self._lock:
            row = self._conn.execute(
                "SELECT body, expires_at_ts FROM ready_responses WHERE cache_key = ? AND expires_at_ts > ?",
                (cache_key, now_ts),
            ).fetchone()
        if row is None:
            return None
        return bytes(row["body"]), float(row["expires_at_ts"])

    def set_ready(self, cache_key: str, body: bytes, expires_at_ts: float) -> None:
        """Garde les octets d'une réponse jusqu'à `expires_at_ts` ; les réponses expirées partent au passage (une fois par minute)."""
        now_ts = self._clock()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO ready_responses (cache_key, body, expires_at_ts) VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET body = excluded.body, expires_at_ts = excluded.expires_at_ts
                """,
                (cache_key, body, expires_at_ts),
            )
            if now_ts - self._ready_purged_at >= self.READY_PURGE_EVERY_S:
                self._conn.execute("DELETE FROM ready_responses WHERE expires_at_ts <= ?", (now_ts,))
                self._ready_purged_at = now_ts

    def purge_older_than(self, max_age_seconds: float, keep_providers: tuple[str, ...] = ()) -> int:
        """Supprime les entrées plus vieilles que `max_age_seconds` (hors `keep_providers`) et rend leur nombre.

        Au-delà de `METEO_MAX_STALE_SECONDS` une entrée ne peut plus être servie, même en panne de la source : elle ne sert plus à rien.
        """
        cutoff = self._clock() - max_age_seconds
        marks = ",".join("?" for _ in keep_providers)
        sql = "DELETE FROM cache_entries WHERE updated_at_ts < ?" + (f" AND provider NOT IN ({marks})" if marks else "")
        with self._lock, self._conn:
            removed = self._conn.execute(sql, (cutoff, *keep_providers)).rowcount
        return removed

    def is_circuit_open(self, provider: str) -> bool:
        """Indique si le circuit breaker d'un fournisseur est actuellement ouvert."""
        now_ts = self._clock()
        with self._lock:
            row = self._conn.execute(
                "SELECT open_until_ts FROM circuit_state WHERE provider = ?",
                (provider,),
            ).fetchone()
        if row is None:
            return False
        return float(row["open_until_ts"]) > now_ts

    def record_success(self, provider: str) -> None:
        """Réinitialise le compteur d'échecs d'un fournisseur après un appel réussi."""
        now_ts = self._clock()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO circuit_state (provider, fail_count, open_until_ts, last_success_ts, last_error)
                VALUES (?, 0, 0, ?, NULL)
                ON CONFLICT(provider) DO UPDATE SET
                    fail_count = 0,
                    open_until_ts = 0,
                    last_success_ts = excluded.last_success_ts,
                    last_error = NULL
                """,
                (provider, now_ts),
            )

    def record_failure(
        self,
        provider: str,
        error_msg: str,
        fail_threshold: int,
        cooldown_seconds: int,
    ) -> None:
        """Incrémente les échecs et ouvre le circuit breaker si le seuil est atteint."""
        now_ts = self._clock()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT fail_count FROM circuit_state WHERE provider = ?",
                (provider,),
            ).fetchone()
            current_fails = int(row["fail_count"]) if row else 0
            new_fails = current_fails + 1
            open_until = now_ts + cooldown_seconds if new_fails >= fail_threshold else 0.0
            self._conn.execute(
                """
                INSERT INTO circuit_state (provider, fail_count, open_until_ts, last_success_ts, last_error)
                VALUES (?, ?, ?, NULL, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    fail_count = excluded.fail_count,
                    open_until_ts = excluded.open_until_ts,
                    last_error = excluded.last_error
                """,
                (provider, new_fails, open_until, error_msg[:500]),
            )

    def get_provider_state(self, provider: str) -> dict[str, Any]:
        """Retourne l'état synthétique d'un fournisseur pour `/v1/health`."""
        now_ts = self._clock()
        with self._lock:
            row = self._conn.execute(
                "SELECT fail_count, open_until_ts, last_success_ts, last_error FROM circuit_state WHERE provider = ?",
                (provider,),
            ).fetchone()
        if row is None:
            return {
                "circuit_open": False,
                "last_success_at": None,
                "last_error": None,
            }
        last_success_ts = row["last_success_ts"]
        return {
            "circuit_open": float(row["open_until_ts"]) > now_ts,
            "last_success_at": datetime.fromtimestamp(last_success_ts, tz=UTC) if last_success_ts else None,
            "last_error": row["last_error"],
        }

    # Async wrappers offloading SQLite I/O and JSON serialization off the asyncio event loop.

    async def aclose(self) -> None:
        """Close the SQLite connection on a worker thread."""
        await asyncio.to_thread(self.close)

    async def aping(self) -> bool:
        """Check SQLite readiness on a worker thread."""
        return await asyncio.to_thread(self.ping)

    async def aget_cache(self, cache_key: str) -> tuple[Any, float] | None:
        """Read and deserialize a cached entry on a worker thread."""
        return await asyncio.to_thread(self.get_cache, cache_key)

    async def aset_cache(self, cache_key: str, provider: str, payload: Any) -> float:
        """Serialize and store a cached entry on a worker thread."""
        return await asyncio.to_thread(self.set_cache, cache_key, provider, payload)

    async def aget_ready(self, cache_key: str, now_ts: float | None = None) -> tuple[bytes, float] | None:
        """Read a pre-rendered response payload on a worker thread."""
        return await asyncio.to_thread(self.get_ready, cache_key, now_ts)

    async def adelete_cache(self, cache_key: str) -> None:
        """Forget a cache entry on a worker thread."""
        await asyncio.to_thread(self.delete_cache, cache_key)

    async def aset_ready(self, cache_key: str, body: bytes, expires_at_ts: float) -> None:
        """Store a pre-rendered response payload on a worker thread."""
        await asyncio.to_thread(self.set_ready, cache_key, body, expires_at_ts)

    async def apurge_older_than(self, max_age_seconds: float, keep_providers: tuple[str, ...] = ()) -> int:
        """Purge expired cache entries on a worker thread."""
        return await asyncio.to_thread(self.purge_older_than, max_age_seconds, keep_providers)

    async def ais_circuit_open(self, provider: str) -> bool:
        """Check provider circuit breaker state on a worker thread."""
        return await asyncio.to_thread(self.is_circuit_open, provider)

    async def arecord_success(self, provider: str) -> None:
        """Reset provider failure counter on a worker thread."""
        await asyncio.to_thread(self.record_success, provider)

    async def arecord_failure(
        self,
        provider: str,
        error_msg: str,
        fail_threshold: int,
        cooldown_seconds: int,
    ) -> None:
        """Record a provider failure on a worker thread."""
        await asyncio.to_thread(
            self.record_failure, provider, error_msg, fail_threshold, cooldown_seconds
        )

    async def aget_provider_state(self, provider: str) -> dict[str, Any]:
        """Fetch provider circuit breaker summary on a worker thread."""
        return await asyncio.to_thread(self.get_provider_state, provider)
