"""PE-AROME et PE-ARPEGE refusés par le serveur de données de Météo-France (429 `868500`) : une sonde toutes les 30 min.

Relevé du 19/12/2026 sur Oracle, de 14 h 17 à 20 h 29 UTC : 241 requêtes de prévision d'ensemble en 6 h 12 (~39 par heure pour
les deux produits), dont 184 refusées (76 %). Entre deux refus, une réponse de métadonnées (`DescribeCoverage` 200) remettait à
zéro les refus de suite du limiteur (`app/quota.py`, « 429 de pearome (26 de suite) … 300 s », puis « (1 de suite) … 30 s ») :
l'attente repartait de 30 s.

Ici, le vrai limiteur commun (`SharedQuota`) et les vrais lecteurs tournent sur une horloge simulée : six heures de refus durent
moins d'une seconde. Seuls les WCS sont factices (ceux de `tests/test_ensemble.py`), derrière un portail qui refuse.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.collectors import ensemble
from app.collectors.ensemble import RETRY_EVERY_S, PeAromeCollector, PeArpegeCollector, ProbabilityStore
from app.config import Settings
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
    """Le module `asyncio` vu par `app.collectors.ensemble`, sauf `sleep` : les attentes entre deux essais suivent l'horloge simulée."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    async def sleep(self, seconds: float) -> None:
        await self._clock.sleep(seconds)


class RefusingPortal:
    """Le portail devant un WCS factice. Tant que `refused` : les cartes répondent 429 `868500`, la liste des runs une fois sur deux."""

    def __init__(self, wcs: Any, clock: Clock) -> None:
        self.wcs = wcs
        self.clock = clock
        self.refused = True
        self.sent: list[tuple[float, str, int]] = []  # (heure, `GetCoverage` ou `DescribeCoverage`, statut)
        self._describes = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        kind = request.url.path.rsplit("/", 1)[1]
        response = self._answer(request, kind)
        self.sent.append((self.clock.now, kind, response.status_code))
        return response

    def _answer(self, request: httpx.Request, kind: str) -> httpx.Response:
        if self.refused:
            if kind == "DescribeCoverage":
                self._describes += 1
                if self._describes % 2 == 0:  # une réponse de métadonnées entre deux refus
                    return self.wcs(request)
            return httpx.Response(429, text=OUTAGE_BODY)
        return self.wcs(request)


def refused_collector(kind: str, tmp_path: Path, clock: Clock) -> tuple[PeAromeCollector | PeArpegeCollector, RefusingPortal, SharedQuota]:
    """Un lecteur réglé comme en production (concurrence 2), derrière le limiteur commun et un portail qui refuse."""
    quota = SharedQuota(str(tmp_path / "quota.db"), jitter=0.0, clock=clock, sleep=clock.sleep)
    cfg = Settings(METEO_DB_PATH=str(tmp_path / "cache.db"), METEOFRANCE_API_KEY="secret-mf-token-123")
    collector: PeAromeCollector | PeArpegeCollector
    if kind == "arome":
        cfg.pearome_requests_per_minute = 60_000  # le rythme propre du lecteur n'est pas en cause ici : le limiteur commun suffit
        portal = RefusingPortal(FakeAromeWcs(), clock)
        client = httpx.AsyncClient(transport=httpx.MockTransport(portal), event_hooks=quota.event_hooks())
        collector = PeAromeCollector(client, ProbabilityStore(tmp_path / "pearome"), cfg)
    else:
        cfg.pearp_requests_per_minute = 60_000
        portal = RefusingPortal(FakePearpWcs(), clock)
        client = httpx.AsyncClient(transport=httpx.MockTransport(portal), event_hooks=quota.event_hooks())
        collector = PeArpegeCollector(client, ProbabilityStore(tmp_path / "pearp", keep_runs=2), cfg)
    return collector, portal, quota


async def run_like_the_gateway(collector: PeAromeCollector | PeArpegeCollector, clock: Clock, seconds: float) -> None:
    """La boucle de `run_forever` : un `refresh` par minute, sur l'horloge simulée."""
    end = clock.now + seconds
    while clock.now < end:
        await collector.refresh(clock.now)
        await clock.sleep(60)


def tries(sent: list[tuple[float, str, int]]) -> list[float]:
    """Les débuts des essais : des requêtes à moins d'une minute les unes des autres font un seul essai."""
    starts: list[float] = []
    last = float("-inf")
    for at, _, _ in sent:
        if at - last >= 60:
            starts.append(at)
        last = at
    return starts


def per_hour(sent: list[tuple[float, str, int]], start: float, hours: int) -> list[int]:
    return [sum(1 for at, _, _ in sent if start + h * 3600 <= at < start + (h + 1) * 3600) for h in range(hours)]


@pytest.mark.parametrize("kind", ["arome", "arpege"])
async def test_a_refused_ensemble_is_probed_every_30_minutes_even_between_metadata_answers(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock(NOW if kind == "arome" else NOW_PEARP)
    monkeypatch.setattr(ensemble, "asyncio", SimulatedAsyncio(clock))
    collector, portal, quota = refused_collector(kind, tmp_path, clock)
    start = clock.now
    await run_like_the_gateway(collector, clock, 6 * 3600)
    await collector._client.aclose()
    quota.close()

    hours = per_hour(portal.sent, start, 6)
    # Environ 2 requêtes par heure : la première sonde demande la liste des runs puis une carte, les suivantes une carte seulement.
    assert sum(hours) <= 6 * 2 + 2, f"{sum(hours)} requêtes en 6 h ({hours} par heure)"
    assert max(hours) <= 3, hours
    # La liste des runs a bien répondu entre deux refus (métadonnées) ; aucune carte n'est venue.
    assert ("DescribeCoverage", 200) in {(k, s) for _, k, s in portal.sent}
    assert all(s == 429 for _, k, s in portal.sent if k == "GetCoverage")
    starts = tries(portal.sent)
    assert all(b - a >= 1800 for a, b in zip(starts, starts[1:], strict=False)), [round(b - a) for a, b in zip(starts, starts[1:], strict=False)]
    # Le compte des refus de suite n'est jamais reparti de zéro : un refus par sonde, réponses de métadonnées comprises.
    assert collector.refusals == len(starts) >= 12
    assert collector.store.latest() is None and collector.last_error is not None and "868500" in collector.last_error


async def test_a_refused_ensemble_resumes_its_normal_pace_when_maps_come_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock(NOW)
    monkeypatch.setattr(ensemble, "asyncio", SimulatedAsyncio(clock))
    collector, portal, quota = refused_collector("arome", tmp_path, clock)
    await run_like_the_gateway(collector, clock, 2 * 3600)
    assert collector.store.latest() is None

    portal.refused = False  # Météo-France répond de nouveau…
    portal.wcs.broken = {("storm", 30)}  # … mais une échéance n'est pas encore publiée : le run ne peut pas finir au premier essai
    back = clock.now
    await run_like_the_gateway(collector, clock, 60 * 60)
    maps = [at for at, k, s in portal.sent if at >= back and k == "GetCoverage" and s == 200]
    assert maps and maps[0] - back <= 1800 + 60  # à la sonde suivante, au plus tard
    pieces = [p for p in (tmp_path / "pearome" / "partial").glob("*/*.npy") if p.stem != "geometry"]
    assert len(pieces) >= 7 * 17 - 8  # le run est gardé jusqu'à l'échéance manquante (celles d'après attendent qu'elle vienne)
    assert collector.store.latest() is None  # un run incomplet n'est jamais servi
    # Puis le rythme normal : un essai toutes les 3 min pour l'échéance manquante (le premier écart compte aussi le téléchargement
    # du run, ~4 min au rythme du limiteur), plus toutes les 30 min.
    after = tries([sent for sent in portal.sent if sent[0] >= maps[0]])
    gaps = [round(b - a) for a, b in zip(after, after[1:], strict=False)]
    assert len(after) >= 5 and max(gaps) <= 2 * RETRY_EVERY_S and max(gaps[1:]) <= RETRY_EVERY_S + 60, gaps

    portal.wcs.broken = set()
    await run_like_the_gateway(collector, clock, 5 * 60)
    await collector._client.aclose()
    quota.close()
    run = collector.store.latest()
    assert run is not None and run.point(48.85, 2.35)["rain_1mm"][6] == 90  # type: ignore[index]
