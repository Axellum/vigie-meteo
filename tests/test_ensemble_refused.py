"""PE-AROME et PE-ARPEGE refusés par le serveur de données de Météo-France (429 `868500`) : demander au rythme qu'il tolère.

Relevé du 17 au 19/12/2026 sur Oracle, en lecture seule (compteurs du limiteur toutes les 15 s dans VictoriaMetrics, heures
d'écriture des 634 cartes gardées dans `partial/`, journaux de la passerelle depuis le 19/12 14 h 17) :

- le refus compte par minute pleine : une requête partie entre la 11e et la 26e seconde d'une minute passe 60 à 82 fois sur 100,
  entre la 41e et la 56e 1 à 10 fois sur 100 ; aucune carte n'est arrivée après la 38e seconde ; l'accès que le refus annonce est
  toujours la minute suivante (médiane + 0,1 min) ;
- nos requêtes partaient à toute seconde puis attendaient 30 s à 5 min : 76 % refusées le 19/12 (~39 requêtes par heure pour les
  deux produits), et les runs lus à 81-98 cartes sur 119 (PE-AROME) ou 101-110 sur 140 (PE-ARPEGE) étaient abandonnés pour le run
  suivant : aucun run complet depuis le 17/12.

Ici, le vrai limiteur commun (`SharedQuota`) et les vrais lecteurs tournent sur une horloge simulée : une journée dure quelques
secondes. Seuls les WCS sont factices (ceux de `tests/test_ensemble.py`), derrière un portail qui refuse comme mesuré.
"""

from __future__ import annotations

import asyncio
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from app import quota as quota_module
from app.collectors import ensemble
from app.collectors.ensemble import RETRY_EVERY_S, PeAromeCollector, PeArpegeCollector, ProbabilityStore
from app.config import Settings
from app.ensemble_grid import ProbabilityRun
from app.quota import SharedQuota
from tests.test_ensemble import NOW, NOW_PEARP, FakeAromeWcs, FakePearpWcs

_real_sleep = asyncio.sleep

# Le corps d'un refus du 19/12/2026 (même forme que celui du 25/11 de `tests/test_quota.py`).
OUTAGE_BODY = (
    '<?xml version="1.0" encoding="UTF-8"?><mw:fault xmlns:mw="http://metwork-framework.org/"><mw:code>868500</mw:code>'
    "<mw:message>Synopsis backend error</mw:message><mw:description>b'{\"code\":\"900804\",\"message\":\"Message throttled out\","
    '"description":"You have exceeded your quota .You can access API after 2026-déc.-19 14:22:00+0000 UTC",'
    "\"nextAccessTime\":\"2026-déc.-19 14:22:00+0000 UTC\"}'</mw:description></mw:fault>"
)

# Part des requêtes PE parties entre la 11e et la 26e seconde d'une minute qui ont été acceptées, par heure UTC (17-19/12/2026,
# les deux produits, 879 requêtes, 77 % acceptées) : la chance qu'une minute laisse passer ses premières secondes.
MEASURED_OPEN_MINUTE = (
    0.87, 0.59, 0.67, 0.61, 0.47, 0.82, 0.89, 0.57, 0.62, 0.69, 0.96, 0.77,
    0.81, 0.50, 0.43, 0.57, 0.81, 0.82, 0.92, 0.62, 0.66, 0.75, 0.93, 0.93,
)  # fmt: skip
# Dans une minute ouverte, les refus reprennent entre la 15e et la 30e seconde (aucun refus relevé avant la 15e, la plupart entre la
# 29e et la 33e, aucune carte après la 38e).
CLOSES_FROM_S, CLOSES_UNTIL_S = 15.0, 30.0
LATE_FROM_S = 21.0  # une requête partie après la 21e seconde d'une minute est partie trop tard
# Un refus en début de minute est suivi d'un autre 79 à 84 fois sur 100 ; une suite de refus dure 6 min en médiane, plus de 43 à
# 66 min une fois sur 10, jusqu'à 91-126 min : 15 min en moyenne.
REFUSED_FOR_MIN = 15.0
# Les minutes ouvertes ne sont que 0,4 fois la part mesurée : la mesure ne voit que les requêtes parties (le code d'avant attendait
# souvent un refus pour en envoyer). Calé pour que le code d'avant refasse son 18/12 en 3 journées tirées : 273 et 296 cartes par
# jour (272 et 223 en vrai), 892 et 934 requêtes (735 et 634), 68 et 67 % refusées (55 et 59 %), 0 à 2 runs complets par jour (0),
# des runs abandonnés à 49-86 et 74-117 cartes (81-98 et 101-110).
OPEN_SCALE = 0.4
LATENCY_S = (0.5, 3.0)  # le temps d'une requête (supposé) : sans lui, des requêtes espacées de 5 s retombent toujours à la même seconde
SEED = 20261218  # le tirage des minutes de la journée simulée
DAY = datetime(2026, 12, 18, tzinfo=UTC).timestamp()


class Clock:
    """Temps simulé, partagé par le limiteur et le lecteur : `sleep` avance l'horloge, puis rend la main aux autres tâches."""

    def __init__(self, start: float) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.0)
        await _real_sleep(0)


class SimulatedAsyncio:
    """Le module `asyncio` vu par `app.collectors.ensemble`, sauf `sleep` (les attentes suivent l'horloge simulée) et `to_thread`
    (sans fil d'exécution : l'ordre où reprennent les tâches ne dépend plus de la vitesse du PC, et une journée se rejoue à
    l'identique)."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    async def sleep(self, seconds: float) -> None:
        await self._clock.sleep(seconds)

    async def to_thread(self, func: Any, /, *args: Any, **kwargs: Any) -> Any:
        await _real_sleep(0)
        return func(*args, **kwargs)


class SimulatedTime:
    """Le module `time` vu par `app.collectors.ensemble`, sauf `monotonic` : l'espacement des requêtes suit l'horloge simulée."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    def monotonic(self) -> float:
        return self._clock.now


def simulate(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    """Le lecteur attend sur l'horloge simulée (ses `asyncio.sleep` et son `time.monotonic`), et lui comme le limiteur commun
    font leurs `asyncio.to_thread` sans fil d'exécution."""
    monkeypatch.setattr(ensemble, "asyncio", SimulatedAsyncio(clock))
    monkeypatch.setattr(ensemble, "time", SimulatedTime(clock))
    monkeypatch.setattr(quota_module, "asyncio", SimulatedAsyncio(clock))


class Portal:
    """Le portail devant un WCS factice ; `sent` garde chaque requête : (heure, `GetCoverage` ou `DescribeCoverage`, statut)."""

    def __init__(self, wcs: Any, clock: Clock) -> None:
        self.wcs = wcs
        self.clock = clock
        self.sent: list[tuple[float, str, int]] = []
        self._latency = random.Random(7)

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Acceptée ou refusée à son arrivée, la réponse revient `LATENCY_S` plus tard."""
        kind = request.url.path.rsplit("/", 1)[1]
        at = self.clock.now
        accepted = self.accepts(kind)
        await self.clock.sleep(self._latency.uniform(*LATENCY_S))
        response = self.wcs(request) if accepted else httpx.Response(429, text=OUTAGE_BODY)
        self.sent.append((at, kind, response.status_code))
        return response

    def accepts(self, kind: str) -> bool:
        return True

    def per_hour(self, start: float, hours: int) -> list[int]:
        return [sum(1 for at, _, _ in self.sent if start + h * 3600 <= at < start + (h + 1) * 3600) for h in range(hours)]


class MeasuredPortal(Portal):
    """Des minutes ouvertes (jusqu'à 20-35 s) ou refusées, dans la part de `MEASURED_OPEN_MINUTE` de chaque heure, et des refus qui
    durent `REFUSED_FOR_MIN` minutes en moyenne. Le même tirage pour les deux produits (84 % de leurs requêtes simultanées ont eu le
    même sort)."""

    def __init__(self, wcs: Any, clock: Clock) -> None:
        super().__init__(wcs, clock)
        self._draw = random.Random(SEED)
        self._first = int(clock.now // 60)
        self._minutes: list[tuple[bool, float]] = []

    def minute(self, minute: int) -> tuple[bool, float]:
        """(ouverte, seconde où elle se ferme) : une chaîne de Markov par minute, qui garde la part mesurée de chaque heure."""
        while len(self._minutes) <= minute - self._first:
            at = (self._first + len(self._minutes)) * 60
            share = OPEN_SCALE * MEASURED_OPEN_MINUTE[datetime.fromtimestamp(at, UTC).hour]
            reopen = 1.0 / REFUSED_FOR_MIN
            if not self._minutes:
                chance = share
            elif self._minutes[-1][0]:
                chance = 1.0 - reopen * (1.0 - share) / share
            else:
                chance = reopen
            self._minutes.append((self._draw.random() < chance, self._draw.uniform(CLOSES_FROM_S, CLOSES_UNTIL_S)))
        return self._minutes[minute - self._first]

    def accepts(self, kind: str) -> bool:
        opened, closes = self.minute(int(self.clock.now // 60))
        return opened and self.clock.now % 60 < closes


class RefusingPortal(Portal):
    """Tant que `refused` : les cartes répondent 429 `868500`, la liste des runs une fois sur deux seulement."""

    def __init__(self, wcs: Any, clock: Clock) -> None:
        super().__init__(wcs, clock)
        self.refused = True
        self._describes = 0

    def accepts(self, kind: str) -> bool:
        if not self.refused:
            return True
        if kind == "DescribeCoverage":
            self._describes += 1
            return self._describes % 2 == 0  # une réponse de métadonnées entre deux refus
        return False


def collector_behind(
    kind: str, tmp_path: Path, clock: Clock, portal_type: type[Portal]
) -> tuple[PeAromeCollector | PeArpegeCollector, Any, SharedQuota, list[datetime]]:
    """Un lecteur réglé comme en production (concurrence 2, 12 ou 10 requêtes par minute), derrière le limiteur commun.

    Rend aussi la liste des runs complets écrits, dans l'ordre."""
    quota = SharedQuota(str(tmp_path / "quota.db"), jitter=0.0, clock=clock, sleep=clock.sleep)
    cfg = Settings(METEO_DB_PATH=str(tmp_path / "cache.db"), METEOFRANCE_API_KEY="secret-mf-token-123")
    collector: PeAromeCollector | PeArpegeCollector
    if kind == "arome":
        portal = portal_type(FakeAromeWcs(), clock)
        client = httpx.AsyncClient(transport=httpx.MockTransport(portal), event_hooks=quota.event_hooks())
        collector = PeAromeCollector(client, ProbabilityStore(tmp_path / "pearome"), cfg)
    else:
        portal = portal_type(FakePearpWcs(), clock)
        client = httpx.AsyncClient(transport=httpx.MockTransport(portal), event_hooks=quota.event_hooks())
        collector = PeArpegeCollector(client, ProbabilityStore(tmp_path / "pearp", keep_runs=2), cfg)
    collector._now = clock  # l'heure des minutes de Météo-France
    written: list[datetime] = []
    save = collector.store.save

    def save_and_count(run: ProbabilityRun) -> None:
        written.append(run.run)
        save(run)

    collector.store.save = save_and_count  # type: ignore[method-assign]
    return collector, portal, quota, written


async def run_like_the_gateway(collector: PeAromeCollector | PeArpegeCollector, clock: Clock, seconds: float) -> None:
    """La boucle de `run_forever` : un `refresh` par minute, sur l'horloge simulée."""
    end = clock.now + seconds
    while clock.now < end:
        await collector.refresh(clock.now)
        await clock.sleep(60)


async def close(collector: PeAromeCollector | PeArpegeCollector, quota: SharedQuota) -> None:
    await collector._client.aclose()
    quota.close()


def tries(sent: list[tuple[float, str, int]]) -> list[float]:
    """Les débuts des essais : des requêtes à moins d'une minute les unes des autres font un seul essai."""
    starts: list[float] = []
    last = float("-inf")
    for at, _, _ in sent:
        if at - last >= 60:
            starts.append(at)
        last = at
    return starts


@pytest.mark.parametrize("kind", ["arome", "arpege"])
async def test_measured_days_bring_the_runs_complete(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Trois journées tirées comme le 18/12 : 5 runs deviennent dus chaque jour, 15 en tout.

    Le code d'avant en finit 3 (PE-AROME) et 1 (PE-ARPEGE), avec 68 et 67 % de requêtes refusées ; celui-ci 12 et 13, avec 24 et
    29 % refusées, pour autant de requêtes ou moins."""
    runs: list[list[datetime]] = []
    requests = refused = late = 0
    for day, seed in enumerate((1, 2, 3)):
        monkeypatch.setattr(sys.modules[__name__], "SEED", seed)
        clock = Clock(DAY)
        simulate(monkeypatch, clock)
        (tmp_path / str(day)).mkdir()
        collector, portal, quota, written = collector_behind(kind, tmp_path / str(day), clock, MeasuredPortal)
        await run_like_the_gateway(collector, clock, 24 * 3600)
        await close(collector, quota)
        runs.append(written)
        requests += len(portal.sent)
        refused += sum(1 for _, _, status in portal.sent if status == 429)
        late += sum(1 for at, _, _ in portal.sent if at % 60 >= LATE_FROM_S)

    complete = sum(len(written) for written in runs)
    report = f"{[len(w) for w in runs]} runs complets, {requests} requêtes, {refused} refusées, {late} parties après la 21e s"
    assert complete >= 10, report
    assert all(written == sorted(written) for written in runs), report  # jamais un run plus ancien après un plus récent
    maps = 7 * 17 if kind == "arome" else 4 * 35
    assert requests <= 2 * complete * maps, report  # pas plus de 2 requêtes par carte d'un run complet
    assert refused <= requests // 3, report
    assert late <= 3 * 10, report  # avant le premier refus de chaque journée seulement


@pytest.mark.parametrize("kind", ["arome", "arpege"])
async def test_a_refused_ensemble_asks_only_at_the_start_of_a_minute(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refus permanent pendant 6 h, avec une réponse de métadonnées une fois sur deux : une requête par minute ouverte au plus,
    de plus en plus espacées comme le veut le limiteur (5 min au plus), et le compte des refus ne repart jamais de zéro."""
    clock = Clock(NOW if kind == "arome" else NOW_PEARP)
    simulate(monkeypatch, clock)
    collector, portal, quota, written = collector_behind(kind, tmp_path, clock, RefusingPortal)
    start = clock.now
    await run_like_the_gateway(collector, clock, 6 * 3600)
    await close(collector, quota)

    hours = portal.per_hour(start, 6)
    late = [round(at % 60) for at, _, _ in portal.sent[1:] if at % 60 >= LATE_FROM_S]
    assert not late, f"requêtes parties après la 21e seconde : {late}"
    again = portal.sent[1][0] - portal.sent[0][0]
    assert again <= 30 + 61, again  # le 2e essai part à la minute ouverte qui suit les 30 s du limiteur, pas 3 min plus tard
    assert max(hours[1:]) <= 13, hours  # l'attente du limiteur plafonne à 5 min : 12 essais par heure au plus
    assert ("DescribeCoverage", 200) in {(k, s) for _, k, s in portal.sent}
    assert collector.refusals == sum(1 for _, k, s in portal.sent if s == 429) >= 60
    assert not written and collector.last_error is not None and "868500" in collector.last_error


async def test_a_run_read_at_least_half_is_finished_before_the_newer_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock(NOW)  # 18/11 11 h 05 : le run de 09 h est dû
    simulate(monkeypatch, clock)
    collector, portal, quota, written = collector_behind("arome", tmp_path, clock, Portal)
    portal.wcs.broken = {("storm", 51)}  # la dernière échéance du run de 09 h manque : 118 cartes sur 119
    await run_like_the_gateway(collector, clock, 3600)
    assert not written

    clock.now = NOW + 6 * 3600  # 17 h 05 : le run de 15 h est dû, et celui de 09 h n'a que 8 h
    portal.wcs.broken = set()
    before = len(portal.wcs.requests)
    await run_like_the_gateway(collector, clock, 3600)
    await close(collector, quota)
    nine, fifteen = datetime(2026, 11, 18, 9, tzinfo=UTC), datetime(2026, 11, 18, 15, tzinfo=UTC)
    assert written == [nine, fifteen]  # le run de 09 h d'abord, puis celui de 15 h
    asked = [r for r in portal.wcs.requests[before:] if r.url.path.endswith("/GetCoverage")]
    finish_nine = [r for r in asked if "2026-11-18T09.00.00Z" in r.url.params["coverageid"]]
    assert 1 <= len(finish_nine) <= 5, len(finish_nine)  # quelques cartes pour finir celui de 09 h, pas 119


async def test_a_run_read_less_than_half_is_left_for_the_newer_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Le run de 09 h n'a gardé que quelques cartes : quand celui de 15 h est dû, c'est lui qui est lu, sans finir celui de 09 h."""
    clock = Clock(NOW)
    simulate(monkeypatch, clock)
    collector, portal, quota, written = collector_behind("arome", tmp_path, clock, Portal)
    portal.wcs.broken = {("rain_5mm", 3)}  # la 18e carte du run de 09 h manque : il s'arrête bien avant sa moitié
    await run_like_the_gateway(collector, clock, 20 * 60)
    kept = [p for p in (tmp_path / "pearome" / "partial").glob("*/*.npy") if p.stem != "geometry"]
    assert not written and 1 <= len(kept) < 60, len(kept)

    clock.now = NOW + 6 * 3600  # 17 h 05 : le run de 15 h est dû
    portal.wcs.broken = set()
    before = len(portal.wcs.requests)
    await run_like_the_gateway(collector, clock, 3600)
    await close(collector, quota)
    assert written == [datetime(2026, 11, 18, 15, tzinfo=UTC)]
    assert not [r for r in portal.wcs.requests[before:] if "2026-11-18T09.00.00Z" in r.url.params["coverageid"]]


async def test_a_half_read_run_that_is_no_longer_fresh_is_left_for_the_newest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Le run de 09 h, gardé à 118 cartes sur 119, a plus de 14 h (`METEO_PEAROME_MAX_AGE_MINUTES`) quand on y revient : le run le
    plus récent est lu, pas lui."""
    clock = Clock(NOW)
    simulate(monkeypatch, clock)
    collector, portal, quota, written = collector_behind("arome", tmp_path, clock, Portal)
    portal.wcs.broken = {("storm", 51)}
    await run_like_the_gateway(collector, clock, 20 * 60)
    kept = [p for p in (tmp_path / "pearome" / "partial").glob("*/*.npy") if p.stem != "geometry"]
    assert not written and len(kept) == 7 * 17 - 1

    clock.now = datetime(2026, 11, 18, 23, 30, tzinfo=UTC).timestamp()  # le run de 09 h a 14 h 30, celui de 21 h est dû
    portal.wcs.broken = set()
    before = len(portal.wcs.requests)
    await run_like_the_gateway(collector, clock, 3600)
    await close(collector, quota)
    assert written == [datetime(2026, 11, 18, 21, tzinfo=UTC)]
    assert not [r for r in portal.wcs.requests[before:] if "2026-11-18T09.00.00Z" in r.url.params["coverageid"]]


class NineNeverWhole(FakeAromeWcs):
    """Le run de 09 h n'aura jamais sa dernière échéance d'orage ; les autres runs sont entiers."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        coverage = request.url.params["coverageid"]
        last_storm = coverage.startswith("N_PROBA_RFX_40DBZ") and "time(183600)" in request.url.params.get_list("subset")
        if request.url.path.endswith("/GetCoverage") and "2026-11-18T09.00.00Z" in coverage and last_storm:
            self.requests.append(request)
            return httpx.Response(404, text="<mw:fault/>")
        return super().__call__(request)


async def test_a_half_read_run_that_never_completes_does_not_hold_the_newer_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Une carte du run de 09 h ne viendra jamais. Quand le run de 15 h est dû, il est lu dans l'heure, comme avant : sans cela, le
    run de 09 h le retenait jusqu'à ses 14 h (23 h), et le run de 15 h n'était jamais lu."""
    clock = Clock(NOW)  # 18/11 11 h 05 : le run de 09 h est dû
    simulate(monkeypatch, clock)
    collector, portal, quota, written = collector_behind("arome", tmp_path, clock, Portal)
    portal.wcs = NineNeverWhole()
    await run_like_the_gateway(collector, clock, 3600)
    pieces = [p for p in (tmp_path / "pearome" / "partial").glob("*/*.npy") if p.stem != "geometry"]
    assert not written and len(pieces) == 7 * 17 - 1  # tout le run de 09 h, sauf la carte qui ne viendra pas

    clock.now = NOW + 6 * 3600  # 17 h 05 : le run de 15 h est dû, entier chez Météo-France, et celui de 09 h n'a que 8 h
    before = len(portal.wcs.requests)
    await run_like_the_gateway(collector, clock, 3600)
    await close(collector, quota)
    assert written == [datetime(2026, 11, 18, 15, tzinfo=UTC)]
    asked = [r for r in portal.wcs.requests[before:] if r.url.path.endswith("/GetCoverage")]
    again_nine = [r for r in asked if "2026-11-18T09.00.00Z" in r.url.params["coverageid"]]
    assert 1 <= len(again_nine) <= 2, len(again_nine)  # un dernier essai pour le run de 09 h, puis plus rien pour lui


class NineUnreadable(FakeAromeWcs):
    """La dernière échéance d'orage du run de 09 h arrive toujours coupée ; les autres runs sont entiers."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        answer = super().__call__(request)
        coverage = request.url.params["coverageid"]
        last_storm = coverage.startswith("N_PROBA_RFX_40DBZ") and "time(183600)" in request.url.params.get_list("subset")
        if request.url.path.endswith("/GetCoverage") and "2026-11-18T09.00.00Z" in coverage and last_storm:
            return httpx.Response(200, content=answer.content[:-100])
        return answer


async def test_a_half_read_run_with_an_unreadable_map_does_not_hold_the_newer_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """La même chose quand la carte arrive, mais illisible à chaque essai : le run de 15 h n'était jamais lu."""
    clock = Clock(NOW)
    simulate(monkeypatch, clock)
    collector, portal, quota, written = collector_behind("arome", tmp_path, clock, Portal)
    portal.wcs = NineUnreadable()
    await run_like_the_gateway(collector, clock, 3600)
    assert not written and "tronqué" in (collector.last_error or "")

    clock.now = NOW + 6 * 3600  # 17 h 05 : le run de 15 h est dû
    await run_like_the_gateway(collector, clock, 3600)
    await close(collector, quota)
    assert written == [datetime(2026, 11, 18, 15, tzinfo=UTC)]


async def test_a_refused_ensemble_resumes_its_normal_pace_when_maps_come_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock(NOW)
    simulate(monkeypatch, clock)
    collector, portal, quota, written = collector_behind("arome", tmp_path, clock, RefusingPortal)
    await run_like_the_gateway(collector, clock, 2 * 3600)
    assert not written

    portal.refused = False  # Météo-France répond de nouveau…
    portal.wcs.broken = {("storm", 30)}  # … mais une échéance n'est pas encore publiée : le run ne peut pas finir au premier essai
    back = clock.now
    await run_like_the_gateway(collector, clock, 60 * 60)
    maps = [at for at, k, s in portal.sent if at >= back and k == "GetCoverage" and s == 200]
    assert maps and maps[0] - back <= 6 * 60  # à la minute ouverte qui suit la fin de l'attente du limiteur (5 min au plus)
    pieces = [p for p in (tmp_path / "pearome" / "partial").glob("*/*.npy") if p.stem != "geometry"]
    assert len(pieces) >= 7 * 17 - 8  # le run est gardé jusqu'à l'échéance manquante (celles d'après attendent qu'elle vienne)
    assert collector.refusals == 0 and not written
    # Puis le rythme normal : un essai toutes les 3 min pour l'échéance manquante (chacun rapporte une carte de plus avant elle).
    missing = next(at for at, k, s in portal.sent if at >= back and s == 404)
    after = tries([sent for sent in portal.sent if sent[0] > missing])
    gaps = [round(b - a) for a, b in zip(after, after[1:], strict=False)]
    assert len(after) >= 5 and max(gaps) <= RETRY_EVERY_S + 60, gaps

    portal.wcs.broken = set()
    await run_like_the_gateway(collector, clock, 10 * 60)
    await close(collector, quota)
    run = collector.store.latest()
    assert written and run is not None and run.point(48.85, 2.35)["rain_1mm"][6] == 90  # type: ignore[index]


def test_the_wait_after_a_refusal_is_the_one_of_the_shared_quota(tmp_path: Path) -> None:
    quota = SharedQuota(str(tmp_path / "quota.db"))
    assert quota.default_cooldown == ensemble.QUOTA_COOLDOWN_S
    quota.close()
