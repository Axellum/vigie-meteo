"""Un seul processus lit les runs d'ensemble (PE-AROME, PE-ARPEGE) tant qu'il vit ; l'autre n'envoie aucune requête.

La passerelle tourne à deux processus (`uvicorn --workers 2`), chacun avec ses lecteurs. Avant, ils se relayaient d'un essai à
l'autre (verrou `.lock`, pris le temps d'un essai) : chacun gardait en mémoire sa copie du run en cours et redemandait les cartes que
l'autre avait rangées, et chacun avait son propre état « début de minute seulement » après un refus de Météo-France.

Trois niveaux ici : les vrais lecteurs avec une élection simulée (qui demande quoi, la reprise à la mort du lecteur), `elect_reader`
derrière un `flock` factice (tous les systèmes), et deux vrais processus avec le vrai `flock`, dont un tué (là où `fcntl` existe).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import httpx
import pytest

from app.collectors import ensemble
from app.collectors.ensemble import READER_LOCK, PeAromeCollector, PeArpegeCollector, ProbabilityStore, elect_reader
from app.config import Settings
from tests.test_ensemble import NOW, NOW_PEARP, FakeAromeWcs, FakePearpWcs

ROOT = Path(__file__).resolve().parent.parent


class Kernel:
    """Le verrou de lecteur comme le système le tient : au premier processus qui le demande, jusqu'à sa mort."""

    def __init__(self) -> None:
        self.holder: dict[str, str] = {}

    def elect(self, process: str) -> Callable[[Path], bool]:
        def ask(directory: Path) -> bool:
            return self.holder.setdefault(str(directory), process) == process

        return ask

    def kill(self, process: str) -> None:
        for directory in [d for d, holder in self.holder.items() if holder == process]:
            del self.holder[directory]


def process(kind: str, tmp_path: Path, wcs: Any, kernel: Kernel, name: str) -> PeAromeCollector | PeArpegeCollector:
    """Le lecteur d'un processus de la passerelle : rien en mémoire, le dossier commun, ses requêtes marquées à son nom."""
    cfg = Settings(
        METEO_DB_PATH=str(tmp_path / "cache.db"),
        METEOFRANCE_API_KEY="secret-mf-token-123",
        METEO_PEAROME_CONCURRENCY=4,
        METEO_PEARP_CONCURRENCY=4,
    )
    cfg.pearome_requests_per_minute = cfg.pearp_requests_per_minute = 60_000  # pas d'attente en test
    client = httpx.AsyncClient(transport=httpx.MockTransport(wcs), headers={"x-worker": name})
    collector: PeAromeCollector | PeArpegeCollector
    if kind == "arome":
        collector = PeAromeCollector(client, ProbabilityStore(tmp_path / "pearome"), cfg)
    else:
        collector = PeArpegeCollector(client, ProbabilityStore(tmp_path / "pearp", keep_runs=2), cfg)
    collector._elect = kernel.elect(name)
    return collector


def sent_by(wcs: Any, name: str, path: str = "") -> int:
    """Les requêtes parties d'un processus : cartes (`GetCoverage`) et listes de runs (`DescribeCoverage`) comprises."""
    return sum(1 for r in wcs.requests if r.headers["x-worker"] == name and r.url.path.endswith(path))


@pytest.mark.parametrize("kind", ["arome", "arpege"])
async def test_the_other_process_never_asks_and_takes_over_when_the_reader_dies(kind: str, tmp_path: Path) -> None:
    """Le lecteur lit un run auquel il manque une carte ; l'autre processus vérifie chaque minute pendant une demi-heure sans rien
    envoyer. Le lecteur meurt : l'autre prend sa place à sa vérification suivante et ne demande que les cartes jamais gardées."""
    if kind == "arome":
        wcs: Any = FakeAromeWcs()
        wcs.broken = {("storm", 30)}
        now, maps, run_at = NOW, 119, datetime(2026, 11, 18, 9, tzinfo=UTC)
    else:
        wcs = FakePearpWcs()
        wcs.missing_members = {34}
        now, maps, run_at = NOW_PEARP, 140, datetime(2026, 11, 18, 6, tzinfo=UTC)
    kernel = Kernel()
    reader = process(kind, tmp_path, wcs, kernel, "a")
    other = process(kind, tmp_path, wcs, kernel, "b")

    assert await reader.refresh(now) is False  # une carte manque : le run n'est pas écrit
    assert sent_by(wcs, "a", "/GetCoverage") > 10
    for minute in range(1, 31):  # la boucle de `run_forever` des deux processus
        assert await other.refresh(now + 60 * minute) is False
        assert await reader.refresh(now + 60 * minute + 1) is False
    assert sent_by(wcs, "b") == 0  # ni carte, ni liste de runs
    asked_by_reader = sent_by(wcs, "a")

    partial = other.store.directory / "partial" / str(int(run_at.timestamp()))
    kept = len([piece for piece in partial.glob("*.npy") if piece.stem != "geometry"])  # une carte gardée par fichier
    assert kept > 10
    kernel.kill("a")  # le système rend le verrou du processus mort
    if kind == "arome":
        wcs.broken = set()
    else:
        wcs.missing_members = set()
    assert await other.refresh(now + 31 * 60) is True  # sa vérification suivante : il lit, et finit le run
    assert sent_by(wcs, "b", "/GetCoverage") == maps - kept  # depuis les cartes gardées sur disque, rien n'est redemandé
    assert sent_by(wcs, "a") == asked_by_reader
    written = other.store.latest()
    assert written is not None and written.run == run_at

    restarted = process(kind, tmp_path, wcs, kernel, "c")  # uvicorn relance un processus : la place est prise
    later = now + 6 * 3600  # le run suivant est dû
    assert await restarted.refresh(later) is False
    assert sent_by(wcs, "c") == 0
    asked_by_new_reader = sent_by(wcs, "b")
    assert await other.refresh(later) is True
    assert sent_by(wcs, "b") > asked_by_new_reader and sent_by(wcs, "c") == 0


async def test_each_product_has_its_own_reader(tmp_path: Path) -> None:
    """Un dossier par produit, donc une élection par produit : le lecteur de PE-AROME n'empêche pas un autre processus de lire PE-ARPEGE."""
    arome_wcs, arpege_wcs, kernel = FakeAromeWcs(), FakePearpWcs(), Kernel()
    assert await process("arome", tmp_path, arome_wcs, kernel, "a").refresh(NOW) is True
    assert await process("arpege", tmp_path, arpege_wcs, kernel, "b").refresh(NOW_PEARP) is True
    assert await process("arome", tmp_path, arome_wcs, kernel, "b").refresh(NOW + 6 * 3600) is False
    assert await process("arpege", tmp_path, arpege_wcs, kernel, "a").refresh(NOW_PEARP + 6 * 3600) is False
    assert sent_by(arome_wcs, "b") == 0 and sent_by(arpege_wcs, "a") == 0


class FakeFcntl:
    """`fcntl.flock` comme le noyau : le verrou d'un fichier est à qui l'a ouvert, et fermer le fichier (ou mourir) le rend."""

    LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8

    def __init__(self) -> None:
        self.owner: dict[str, IO[str]] = {}
        self.asked: list[tuple[str, int, IO[str]]] = []

    def flock(self, handle: IO[str], operation: int) -> None:
        path = os.path.abspath(handle.name)
        self.asked.append((Path(path).name, operation, handle))
        owner = self.owner.get(path)
        if operation & self.LOCK_UN:
            if owner is handle:
                del self.owner[path]
            return
        if owner is not None and owner is not handle and not owner.closed:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        self.owner[path] = handle


@pytest.fixture
def kernel(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeFcntl]:
    fake = FakeFcntl()
    monkeypatch.setattr(ensemble, "fcntl", fake)
    yield fake
    for _, _, handle in fake.asked:
        handle.close()


def test_the_reader_lock_is_kept_for_life_and_passes_on_at_death(
    tmp_path: Path, kernel: FakeFcntl, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "pearome"  # pas encore créé : le premier démarrage
    first: dict[str, IO[str]] = {}
    second: dict[str, IO[str]] = {}

    monkeypatch.setattr(ensemble, "_reader_handles", first)  # le premier processus
    assert elect_reader(directory) is True
    assert elect_reader(directory) is True  # toujours lui, sans redemander le verrou
    assert [(name, operation) for name, operation, _ in kernel.asked] == [(READER_LOCK, kernel.LOCK_EX | kernel.LOCK_NB)]
    assert READER_LOCK != ".lock"  # pas le verrou d'un essai (`_aexclusive`), que le lecteur prend et rend à chaque essai
    (held,) = first.values()
    assert not held.closed  # gardé : le fichier reste ouvert, le verrou n'est jamais rendu par le code

    monkeypatch.setattr(ensemble, "_reader_handles", second)  # l'autre processus
    for _ in range(3):  # une vérification par minute
        assert elect_reader(directory) is False
    assert second == {}
    refused = [handle for _, _, handle in kernel.asked[1:]]
    assert len(refused) == 3 and all(handle.closed for handle in refused)  # redemandé à chaque fois, sans laisser un fichier ouvert

    held.close()  # le premier processus meurt : le système ferme ses fichiers, donc rend son verrou
    assert elect_reader(directory) is True
    assert elect_reader(directory) is True
    assert len(kernel.asked) == 5 and not second[os.path.abspath(directory)].closed


def test_two_folders_are_two_locks_and_the_same_folder_is_one(
    tmp_path: Path, kernel: FakeFcntl, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ensemble, "_reader_handles", {})
    assert elect_reader(tmp_path / "pearome") is True
    assert elect_reader(tmp_path / "pearp") is True
    assert elect_reader(tmp_path / "other" / ".." / "pearome") is True  # le même dossier écrit autrement : le même verrou
    assert len(kernel.asked) == 2
    monkeypatch.setattr(ensemble, "_reader_handles", {})  # un autre processus
    assert elect_reader(tmp_path / "pearome") is False and elect_reader(tmp_path / "pearp") is False


def test_without_flock_the_single_process_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sous Windows, pas de `fcntl` : un seul processus en développement, il lit."""
    monkeypatch.setattr(ensemble, "fcntl", None)
    assert elect_reader(tmp_path / "pearome") is True
    assert not (tmp_path / "pearome").exists()


def check(proc: subprocess.Popen[str], timeout: float = 120.0) -> tuple[str, int]:
    """Une vérification du processus (un `refresh`) : son rôle et le nombre de requêtes qu'il a envoyées depuis son démarrage."""
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write("\n")
    proc.stdin.flush()
    answer: list[str] = []
    reading = threading.Thread(target=lambda: answer.append(proc.stdout.readline()), daemon=True)  # type: ignore[union-attr]
    reading.start()
    reading.join(timeout)
    assert answer and answer[0], f"le processus n'a pas répondu (code {proc.poll()})"
    role, sent = answer[0].split()
    return role, int(sent)


@pytest.mark.skipif(ensemble.fcntl is None, reason="pas de flock sous Windows : un seul processus en développement")
def test_two_real_processes_one_reads_and_the_other_takes_over_when_it_is_killed(tmp_path: Path) -> None:
    """Deux vrais processus Python et le vrai `flock`. Le lecteur est tué (SIGKILL : aucun code de nettoyage ne tourne)."""
    env = {**os.environ, "PYTHONPATH": str(ROOT)}

    def start() -> subprocess.Popen[str]:
        return subprocess.Popen(
            [sys.executable, "-m", "tests.ensemble_reader_worker", str(tmp_path)],
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    procs = [start(), start()]
    first, second = procs
    try:
        role, asked = check(first)
        assert role == "reader" and asked > 50  # la liste des runs, puis les cartes publiées
        for _ in range(3):
            assert check(second) == ("other", 0)
            assert check(first)[0] == "reader"
        first.kill()
        first.wait(timeout=30)
        role, asked = check(second)
        assert role == "reader" and 0 < asked < 119 // 2  # il reprend depuis les cartes gardées sur disque
        procs.append(start())  # uvicorn relance un processus : la place est prise
        assert check(procs[2]) == ("other", 0)
        assert check(second)[0] == "reader"
    finally:
        for proc in procs:
            proc.kill()
            proc.communicate()
