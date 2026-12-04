"""Réglages SQLite du cache : WAL, cache de pages et projection mémoire élargis, tris en mémoire, attente d'un verrou."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest

from app.cache import CacheStore
from app.quota import SharedQuota


def pragma(store: CacheStore, name: str) -> object:
    with store._lock:
        return store._conn.execute(f"PRAGMA {name}").fetchone()[0]


def test_the_connection_is_set_up_for_wal_and_wide_caches(tmp_path: Path) -> None:
    store = CacheStore(str(tmp_path / "cache.db"))
    assert str(pragma(store, "journal_mode")).lower() == "wal"
    assert pragma(store, "synchronous") == 1  # NORMAL
    assert pragma(store, "cache_size") == -16384  # 16 Mo
    assert pragma(store, "mmap_size") == 268435456  # 256 Mo
    assert pragma(store, "temp_store") == 2  # MEMORY
    assert pragma(store, "busy_timeout") == 5000
    store.close()


def test_the_cache_still_stores_and_reads_back(tmp_path: Path) -> None:
    store = CacheStore(str(tmp_path / "cache.db"))
    payload = {"hourly": {"temperature_2m": [1.5, 2.5]}}
    stamp = store.set_cache("k", "open-meteo", payload)
    assert store.get_cache("k") == (payload, stamp)
    store.close()


def _index_names(store: CacheStore, table: str) -> set[str]:
    with store._lock:
        rows = store._conn.execute(f"PRAGMA index_list({table})").fetchall()
    return {row[1] for row in rows}


def _query_plan(store: CacheStore, sql: str, params: tuple[object, ...]) -> list[str]:
    with store._lock:
        rows = store._conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
    return [row[3] for row in rows]


def test_cache_indexes_exist_and_guide_purge_queries(tmp_path: Path) -> None:
    store = CacheStore(str(tmp_path / "cache.db"))
    try:
        assert "idx_cache_entries_updated_at_provider" in _index_names(store, "cache_entries")
        assert "idx_ready_responses_expires_at" in _index_names(store, "ready_responses")

        cache_plan = _query_plan(
            store,
            "DELETE FROM cache_entries WHERE updated_at_ts < ? AND provider NOT IN (?)",
            (1000.0, "meteofrance-dpclim"),
        )
        assert any("USING INDEX idx_cache_entries_updated_at_provider" in detail for detail in cache_plan), cache_plan

        ready_plan = _query_plan(
            store,
            "DELETE FROM ready_responses WHERE expires_at_ts <= ?",
            (1000.0,),
        )
        assert any("USING INDEX idx_ready_responses_expires_at" in detail for detail in ready_plan), ready_plan
    finally:
        store.close()


def _run_concurrent_init_trial(cache_db: Path, quota_db: Path, threads_per_trial: int) -> None:
    barrier = threading.Barrier(threads_per_trial)
    errors: list[Exception] = []
    stores: list[CacheStore] = []
    quotas: list[SharedQuota] = []
    results_lock = threading.Lock()

    def worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            c = CacheStore(str(cache_db))
            q = SharedQuota(str(quota_db))
            with results_lock:
                stores.append(c)
                quotas.append(q)
        except Exception as exc:  # pragma: no cover - asserted empty below
            with results_lock:
                errors.append(exc)

    workers = [threading.Thread(target=worker) for _ in range(threads_per_trial)]
    for t in workers:
        t.start()
    for t in workers:
        t.join(timeout=15.0)

    try:
        assert errors == [], f"Concurrent init failed with errors: {errors}"
        assert len(stores) == threads_per_trial
        assert len(quotas) == threads_per_trial
        assert str(pragma(stores[0], "journal_mode")).lower() == "wal"
        assert pragma(stores[0], "busy_timeout") == 5000
        assert "idx_cache_entries_updated_at_provider" in _index_names(stores[0], "cache_entries")
        assert "idx_ready_responses_expires_at" in _index_names(stores[0], "ready_responses")
    finally:
        for c in stores:
            c.close()
        for q in quotas:
            q.close()


def test_concurrent_cache_store_and_quota_init_never_raises_database_is_locked(tmp_path: Path) -> None:
    """Concurrent multi-thread initialization on fresh SQLite files must succeed without OperationalError."""
    for trial in range(15):
        _run_concurrent_init_trial(tmp_path / f"cache_{trial}.db", tmp_path / f"quota_{trial}.db", 4)


def test_cache_store_closes_connection_when_init_schema_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed CacheStore.__init__ must close the underlying sqlite3 connection instead of leaking it."""
    closed = False
    orig_connect = sqlite3.connect

    class SpyConnection:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def close(self) -> None:
            nonlocal closed
            closed = True
            self._inner.close()

    def spy_connect(*args: object, **kwargs: object) -> SpyConnection:
        return SpyConnection(orig_connect(*args, **kwargs))  # type: ignore[arg-type]

    def fail_schema(self: CacheStore) -> None:
        raise sqlite3.OperationalError("simulated failure")

    monkeypatch.setattr("app.cache.sqlite3.connect", spy_connect)
    monkeypatch.setattr(CacheStore, "_init_schema", fail_schema)

    with pytest.raises(sqlite3.OperationalError, match="simulated failure"):
        CacheStore(str(tmp_path / "broken.db"))
    assert closed is True
