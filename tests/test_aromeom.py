"""AROME-OM : décodage des paquets multi-champs (CCSDS), fenêtres, séries horaires recollées, téléchargement et route `/v1/overseas`.

Les fichiers de test reprennent la structure relevée le 18/11/2026 dans le paquet `SP1` d'AROME-OM-ANTIL (945 x 529 nœuds à 0,025° du nord
vers le sud depuis 22,9° N et 284,7° E ; CCSDS 16 bits ; pluie en cumul depuis le début du run, rafale en maximum de l'heure). Les cartes sont
petites (la grille entière n'est pas utile aux tests) mais gardent la même origine et le même pas.
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.aromeom_grid import STEPS, VARIABLES, AromeOmStore, crop_of, find_window, merged_series
from app.collectors.aromeom import (
    KEYS,
    RETRY_EVERY_S,
    AromeOmCollector,
    RunIncompleteError,
    extract_step,
    run_candidates,
    run_stamp,
)
from app.collectors.grib2 import LatLonGrid
from app.collectors.grib2_fields import decode_fields
from app.config import Settings
from app.main import create_app
from tests.grib_fields import field_message

RUN = datetime(2026, 11, 18, 0, tzinfo=UTC)
ANTIL_NORTH, ANTIL_WEST = 22.9, 284.7
NI, NJ = 945, 529  # la carte entière du territoire : la découpe des fenêtres en dépend
POINT = (14.6, -61.0)  # la Martinique


def full_map(value: float) -> np.ndarray:
    return np.full((NJ, NI), value, dtype=np.float32)


def sp1(lead: int, temperature: float = 27.0, rain_cumul: float = 0.0, gust_ms: float = 10.0) -> bytes:
    """Un fichier `SP1` d'AROME-OM-ANTIL à l'échéance `lead` : les huit champs lus (rafale, nébulosité et pluie absentes à 0 h)."""
    fields = {
        "t": (full_map(temperature + 273.15), None),
        "rh": (full_map(70.0), None),
        "ff": (full_map(5.0), None),
        "dd": (full_map(90.0), None),
        "pmsl": (full_map(101350.0), None),  # 1 013,5 hPa, en Pa
    }
    if lead > 0:
        fields["gust"] = (full_map(gust_ms), 2)
        fields["cloud"] = (full_map(40.0), None)
        fields["rain"] = (full_map(rain_cumul), 1)
    out = b""
    for name, (values, stat) in fields.items():
        out += field_message(
            values, KEYS[name], RUN, lead, ANTIL_NORTH, ANTIL_WEST, stat=stat, span=lead if name == "rain" else 1,
            decimal=0 if name == "pmsl" else 2, reference_value=100000.0 if name == "pmsl" else 0.0,
        )  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------------ le décodage


def test_decode_fields_reads_ccsds_and_describes_each_field() -> None:
    fields = list(decode_fields(sp1(3, rain_cumul=2.5)))
    by_key = {f.key: f for f in fields}
    assert set(by_key) == set(KEYS.values())
    rain = by_key[KEYS["rain"]]
    assert (rain.lead_hours, rain.stat, rain.range_hours) == (3, 1, 3)
    assert float(rain.grid.values[10, 10]) == pytest.approx(2.5, abs=0.01)
    assert by_key[KEYS["gust"]].stat == 2 and by_key[KEYS["gust"]].range_hours == 1
    temperature = by_key[KEYS["t"]]
    assert (temperature.lead_hours, temperature.stat) == (3, None)
    assert float(temperature.grid.values[0, 0]) == pytest.approx(300.15, abs=0.01)
    grid = temperature.grid
    assert grid.values.shape == (NJ, NI)
    assert grid.lat0 == pytest.approx(22.9 - 0.025 * (NJ - 1)) and grid.dlat == pytest.approx(0.025)  # lat0 = le sud : la ligne 0 est tournée
    assert grid.lon0 == pytest.approx(ANTIL_WEST)
    assert temperature.reference_time == RUN


def test_decode_fields_can_skip_unwanted_fields_and_refuses_a_truncated_file() -> None:
    data = sp1(1)
    only = list(decode_fields(data, {KEYS["t"]}))
    assert [f.key for f in only] == [KEYS["t"]]
    with pytest.raises(ValueError):
        list(decode_fields(data[:-300]))


def test_ccsds_is_read_the_same_whatever_byte_order_its_flags_announce() -> None:
    values = np.arange(4096, dtype=np.float32).reshape(64, 64) / 10
    message = bytearray(field_message(values, KEYS["t"], RUN, 0, 10.0, 300.0))
    flags = 16 + 21 + 72 + 34 + 21  # entête, sections 1, 3 et 4, puis l'octet 22 de la section 5
    assert message[flags] == 14
    message[flags] = 10  # le même message sans AEC_DATA_MSB : ses données compressées ne changent pas
    (field,) = decode_fields(bytes(message))
    assert field.grid.values[::-1] == pytest.approx(values, abs=0.01)


def test_simple_packing_is_still_read() -> None:
    message = field_message(np.full((4, 4), 7.0, dtype=np.float32), KEYS["t"], RUN, 0, 10.0, 300.0, packing=0)
    (field,) = decode_fields(message)
    assert float(field.grid.values[0, 0]) == pytest.approx(7.0)


# ------------------------------------------------------------------------------------------------ les fenêtres


def test_windows_find_islands_and_leave_the_sea_and_metropolitan_france_out() -> None:
    assert find_window(14.6, -61.0).name == "guadeloupe-martinique"  # Fort-de-France
    assert find_window(-21.1, 55.5).name == "reunion"  # Saint-Denis
    assert find_window(-17.55, -149.55).name == "polynesie-societe"  # Papeete
    assert find_window(-22.3, 166.45).name == "nouvelle-caledonie"  # Nouméa
    assert find_window(4.9, -52.3).name == "guyane"  # Cayenne
    assert find_window(-12.8, 45.2).name == "mayotte"
    assert find_window(48.85, 2.35) is None
    assert find_window(0.0, 0.0) is None


def test_crop_of_a_window_inside_the_map_and_outside() -> None:
    grid = LatLonGrid(full_map(0.0), 22.9 - 0.025 * (NJ - 1), ANTIL_WEST, 0.025, 0.025)
    window = find_window(14.6, -61.0)
    crop = crop_of(grid, window)
    assert crop is not None
    assert crop.shape == (93, 61)  # 2,3° x 1,5° à 0,025° (bornes comprises)
    assert crop.lat0 == pytest.approx(14.3, abs=0.013) and crop.lon0 == pytest.approx(-62.1, abs=0.013)
    assert crop.lon0 < 0  # les longitudes de la fenêtre sont ramenées de -180 à 180
    far = find_window(-21.1, 55.5)
    assert crop_of(grid, far) is None  # La Réunion n'est pas dans la carte des Antilles


# ------------------------------------------------------------------------------------------------ une échéance


def test_extract_step_converts_units_and_keeps_the_rain_cumulative() -> None:
    from app.aromeom_grid import TERRITORIES

    out, crops = extract_step(sp1(6, temperature=27.0, rain_cumul=3.0, gust_ms=10.0), RUN, 6, TERRITORIES[0])
    assert set(out) == {"guadeloupe-martinique", "saint-martin-saint-barthelemy"}
    stack = out["guadeloupe-martinique"]
    assert stack.shape == (*crops["guadeloupe-martinique"].shape, len(VARIABLES))
    cell = dict(zip(VARIABLES, stack[5, 5], strict=True))
    assert cell["temperature_c"] == pytest.approx(27.0, abs=0.01)
    assert cell["humidity_pct"] == pytest.approx(70.0, abs=0.01)
    assert cell["wind_kmh"] == pytest.approx(18.0, abs=0.05)  # 5 m/s
    assert cell["gust_kmh"] == pytest.approx(36.0, abs=0.05)  # 10 m/s
    assert cell["pressure_hpa"] == pytest.approx(13.5, abs=0.1)  # 1 013,5 hPa, rangé moins 1 000
    assert cell["precip_mm"] == pytest.approx(3.0, abs=0.01)  # un cumul à ce stade


def test_extract_step_zero_has_no_gust_cloud_or_rain_and_a_wrong_lead_is_refused() -> None:
    from app.aromeom_grid import TERRITORIES

    out, _ = extract_step(sp1(0), RUN, 0, TERRITORIES[0])
    cell = dict(zip(VARIABLES, out["guadeloupe-martinique"][5, 5], strict=True))
    assert cell["temperature_c"] == pytest.approx(27.0, abs=0.01)
    assert np.isnan(cell["gust_kmh"]) and np.isnan(cell["cloud_cover_pct"]) and np.isnan(cell["precip_mm"])
    with pytest.raises(ValueError, match="échéance"):
        extract_step(sp1(4), RUN, 5, TERRITORIES[0])
    with pytest.raises(ValueError, match="absent"):
        only_temperature = field_message(full_map(300.0), KEYS["t"], RUN, 2, ANTIL_NORTH, ANTIL_WEST)
        extract_step(only_temperature, RUN, 2, TERRITORIES[0])  # l'échéance 2 doit avoir tous les champs


async def test_a_file_of_another_run_is_never_stored_under_the_asked_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fichier resté de la veille (même échéance, même grille) : ses heures seraient servies un jour trop tard."""
    from app.collectors import aromeom

    asked_run = RUN + timedelta(days=1)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sp1(int(request.url.params["time"][:3])))  # `sp1` écrit la date de `RUN`

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        collector = AromeOmCollector(client, AromeOmStore(tmp_path / "aromeom"), settings_for(tmp_path))
        monkeypatch.setattr(collector, "_paced", lambda url, params, timeout: client.get(url, params=params))
        work = tmp_path / "work"
        with pytest.raises(ValueError, match="2026-11-18T00:00:00Z dans le fichier du run 2026-11-19T00:00:00Z"):
            await collector._download_territory(asked_run, aromeom.TERRITORIES[0], work)
        assert not list(work.glob("*"))  # rien n'est gardé pour la reprise


@pytest.mark.parametrize(
    ("name", "raw"),
    [("t", 9999.0), ("t", 0.0), ("rh", 9999.0), ("ff", 9999.0), ("dd", 9999.0), ("gust", 9999.0), ("pmsl", 9999.0), ("cloud", 9999.0), ("rain", 9999.0), ("rain", float("nan"))],
)
def test_a_file_with_an_impossible_value_in_a_window_is_refused(monkeypatch: pytest.MonkeyPatch, name: str, raw: float) -> None:
    """Un nœud à 9999 dans le champ `name` : servi tel quel, 9999 K serait une température de 9 726 °C."""
    from app.aromeom_grid import TERRITORIES
    from app.collectors import aromeom

    real = aromeom.decode_fields
    crop = extract_step(sp1(6), RUN, 6, TERRITORIES[0])[1]["guadeloupe-martinique"]
    spot = [(crop.j0 + 5, crop.i0 + 5)]

    def decode(content: bytes, wanted: set):  # type: ignore[no-untyped-def,type-arg]
        for field in real(content, wanted):
            if field.key == KEYS[name]:
                field.grid.values[spot[0]] = raw
            yield field

    monkeypatch.setattr(aromeom, "decode_fields", decode)
    with pytest.raises(ValueError, match="impossible"):
        extract_step(sp1(6), RUN, 6, TERRITORIES[0])
    spot[0] = (0, 0)  # en pleine mer, hors de toutes les fenêtres : jamais servi, sans importance
    extract_step(sp1(6), RUN, 6, TERRITORIES[0])


@pytest.mark.parametrize(
    ("name", "raw", "expected"),
    [("rh", 100.57, 100.0), ("cloud", 100.57, 100.0), ("dd", 360.4, 360.0), ("ff", -0.02, 0.0), ("gust", -0.02, 0.0), ("rh", -0.1, 0.0)],
)
def test_the_noise_of_the_packing_is_brought_back_to_the_edge(monkeypatch: pytest.MonkeyPatch, name: str, raw: float, expected: float) -> None:
    """vigie-api refuse toute la réponse d'un point pour une humidité de 100,57 % : le bruit ne sort pas d'ici."""
    from app.aromeom_grid import TERRITORIES
    from app.collectors import aromeom

    real = aromeom.decode_fields

    def decode(content: bytes, wanted: set):  # type: ignore[no-untyped-def,type-arg]
        for field in real(content, wanted):
            if field.key == KEYS[name]:
                field.grid.values[:] = raw
            yield field

    monkeypatch.setattr(aromeom, "decode_fields", decode)
    k = ("t", "rh", "ff", "dd", "gust", "pmsl", "cloud", "rain").index(name)
    stack = extract_step(sp1(6), RUN, 6, TERRITORIES[0])[0]["guadeloupe-martinique"]
    assert stack[5, 5, k] == expected


# ------------------------------------------------------------------------------------------------ le run, le disque, le recollage


def write_run(store: AromeOmStore, run: datetime, temperature: float, rain_hours: dict[int, float] | None = None) -> None:
    """Un run complet à la main : une fenêtre par nom, la Martinique avec `temperature` partout et la pluie des heures données."""
    from app.aromeom_grid import WINDOWS, Crop

    epoch = int(run.timestamp())
    work = store.work_dir(epoch)
    work.mkdir(parents=True, exist_ok=True)
    crops = {}
    for window in WINDOWS:
        crop = Crop(0, 3, 0, 3, (window.lat[0] + window.lat[1]) / 2 - 0.025, (window.lon[0] + window.lon[1]) / 2 - 0.025, 0.025, 0.025)
        array = np.full((STEPS, 3, 3, len(VARIABLES)), np.nan, dtype=np.float16)
        array[..., VARIABLES.index("temperature_c")] = temperature
        array[..., VARIABLES.index("pressure_hpa")] = 13.5
        array[1:, ..., VARIABLES.index("precip_mm")] = 0.0
        for lead, mm in (rain_hours or {}).items():
            array[lead, ..., VARIABLES.index("precip_mm")] = mm
        np.save(work / f"{window.name}.npy", array)
        crops[window.name] = crop
    store.finish(epoch, crops)


def test_store_lists_loads_purges_and_reads_a_point(tmp_path: Path) -> None:
    store = AromeOmStore(tmp_path / "aromeom", keep_runs=2)
    assert store.epochs() == [] and store.latest_runs() == []
    for hours in (0, 6, 12):
        write_run(store, RUN + timedelta(hours=hours), temperature=20.0 + hours)
    assert len(store.epochs()) == 3
    assert store.purge() == 1 and len(store.epochs()) == 2
    runs = store.latest_runs(2)
    assert [r.run for r in runs] == [RUN + timedelta(hours=12), RUN + timedelta(hours=6)]
    window = find_window(*POINT)
    lat = (window.lat[0] + window.lat[1]) / 2
    lon = (window.lon[0] + window.lon[1]) / 2
    hours = runs[0].hours(lat, lon)
    assert hours is not None and hours[3]["temperature_c"] == pytest.approx(32.0)
    assert hours[3]["pressure_hpa"] == pytest.approx(1013.5)
    assert hours[0]["precip_mm"] is None  # NaN : l'échéance 0 n'a pas de pluie
    assert runs[0].node_latlon(lat, lon) is not None
    assert runs[0].hours(48.85, 2.35) is None
    assert store.latest_runs(1)[0] is runs[0]  # le même objet tant qu'aucun run plus récent n'est écrit


@pytest.mark.parametrize("kept", [0, 50, 200])
def test_a_damaged_newest_run_gives_way_to_the_previous_one(tmp_path: Path, kept: int) -> None:
    store = AromeOmStore(tmp_path)
    write_run(store, RUN, temperature=20.0)
    newer = RUN + timedelta(hours=6)
    write_run(store, newer, temperature=30.0)
    damaged = tmp_path / str(int(newer.timestamp())) / "guadeloupe-martinique.npy"
    damaged.write_bytes(damaged.read_bytes()[:kept])  # 0 : le fichier vide que laisse une coupure de courant
    assert [r.run for r in store.latest_runs(2)] == [RUN]


def test_an_unfinished_run_is_never_listed_or_served(tmp_path: Path) -> None:
    store = AromeOmStore(tmp_path)
    (store.work_dir(int(RUN.timestamp()))).mkdir(parents=True)
    assert store.epochs() == [] and store.latest_runs() == []


def test_latest_runs_concurrent_finish_never_evicts_newly_finished_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AromeOmStore.latest_runs must read epochs under _lock so concurrent runs cannot evict a newly finished epoch."""
    store = AromeOmStore(tmp_path, keep_runs=4)
    write_run(store, RUN, temperature=20.0)
    write_run(store, RUN + timedelta(hours=6), temperature=22.0)

    orig_epochs = store.epochs
    lock_states: list[bool] = []

    def spy_epochs() -> list[int]:
        lock_states.append(store._lock.locked())
        return orig_epochs()

    monkeypatch.setattr(store, "epochs", spy_epochs)
    assert len(store.latest_runs(2)) == 2
    assert lock_states == [True]
    monkeypatch.setattr(store, "epochs", orig_epochs)

    errors: list[Exception] = []
    final_run = RUN + timedelta(hours=18)
    final_epoch = int(final_run.timestamp())
    stop = threading.Event()

    def reader() -> None:
        try:
            while not stop.is_set():
                store.latest_runs(2)
        except Exception as exc:  # pragma: no cover - asserted empty below
            errors.append(exc)

    readers = [threading.Thread(target=reader) for _ in range(4)]
    for t in readers:
        t.start()
    try:
        for h in (12, 18):
            write_run(store, RUN + timedelta(hours=h), temperature=24.0 + h)
            store.latest_runs(2)
    finally:
        stop.set()
        for t in readers:
            t.join(timeout=5.0)

    assert errors == []
    assert final_epoch in store._memory


def test_merged_series_takes_the_newest_run_for_each_hour_and_keeps_the_previous_gust(tmp_path: Path) -> None:
    store = AromeOmStore(tmp_path)
    write_run(store, RUN, temperature=20.0, rain_hours={4: 2.0})
    write_run(store, RUN + timedelta(hours=6), temperature=30.0)
    runs = store.latest_runs(2)
    window = find_window(*POINT)
    lat, lon = (window.lat[0] + window.lat[1]) / 2, (window.lon[0] + window.lon[1]) / 2
    series = dict(merged_series(runs, lat, lon))
    assert series[RUN + timedelta(hours=3)]["temperature_c"] == pytest.approx(20.0)  # avant le run récent : le précédent
    assert series[RUN + timedelta(hours=6)]["temperature_c"] == pytest.approx(30.0)  # le récent l'emporte
    assert series[RUN + timedelta(hours=4)]["precip_mm"] == pytest.approx(2.0)
    assert series[RUN + timedelta(hours=6)]["precip_mm"] == pytest.approx(0.0)  # le run récent n'a pas de pluie à +0 h : l'heure garde celle du run précédent
    assert max(series) == RUN + timedelta(hours=6 + 48)
    assert merged_series(runs, 48.85, 2.35) is None


def test_run_candidates_follow_the_publication_delay() -> None:
    at = datetime(2026, 11, 18, 8, 29, tzinfo=UTC)  # 510 min après 00 h : tout juste avant le délai
    assert run_candidates(at, 510)[0] == datetime(2026, 11, 17, 18, tzinfo=UTC)
    at = datetime(2026, 11, 18, 8, 31, tzinfo=UTC)
    assert run_candidates(at, 510) == [datetime(2026, 11, 18, 0, tzinfo=UTC), datetime(2026, 11, 17, 18, tzinfo=UTC)]
    assert run_stamp(RUN) == "2026-11-18T00:00:00Z"


# ------------------------------------------------------------------------------------------------ le téléchargement et la route


def settings_for(tmp_path: Path) -> Settings:
    return Settings(  # type: ignore[call-arg]
        METEOFRANCE_API_KEY="k" * 40, METEO_API_KEY=None, METEO_DB_PATH=str(tmp_path / "cache.db"), METEO_AROMEOM_DIR=str(tmp_path / "aromeom"),
        METEO_AROMEOM_REQUESTS_PER_MINUTE=30,
    )


def test_collector_downloads_a_run_only_when_listed_and_stores_the_fifteenth_hour(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = settings_for(tmp_path)
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        params = dict(request.url.params)
        if "/product" not in request.url.path:
            return httpx.Response(200, json={"links": [{"time": "000H"}]})
        lead = int(params["time"][:3])
        if "ANTIL" not in request.url.path:
            return httpx.Response(404)
        return httpx.Response(200, content=sp1(lead, rain_cumul=1.0 * lead))

    async def go() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            collector = AromeOmCollector(client, AromeOmStore(tmp_path / "aromeom"), cfg)
            monkeypatch.setattr(collector, "_paced", lambda url, params, timeout: client.get(url, params=params, headers=collector._headers()))
            now = (RUN + timedelta(hours=9)).timestamp()
            assert await collector.refresh(now) is False  # ANTIL est lu, GUYANE répond 404 : le run n'est pas complet, rien n'est servi
            assert collector.store.epochs() == [] and "échéance" in (collector.last_error or "")
            assert (collector.store.work_dir(int(RUN.timestamp())) / "guadeloupe-martinique.npy").is_file()
            before = len(asked)
            collector._last_try = 0.0
            assert await collector.refresh(now) is False
            antil_asked = [u for u in asked[before:] if "AROME-OM-ANTIL" in u and "/product" in u]
            assert antil_asked == []  # le territoire déjà lu n'est pas relu à la reprise

    import asyncio

    asyncio.run(go())
    assert any("referencetime=2026-11-18T00%3A00%3A00Z" in u for u in asked)


def test_an_interrupted_territory_resumes_at_the_missing_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    published = {"until": 3}
    asked: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/product" not in request.url.path:
            return httpx.Response(200, json={"links": [{"time": "000H"}]})
        if "ANTIL" not in request.url.path:
            return httpx.Response(404)
        lead = int(request.url.params["time"][:3])
        if lead > published["until"]:
            return httpx.Response(404)
        asked.append(lead)
        return httpx.Response(200, content=sp1(lead, rain_cumul=0.5 * lead))

    async def go() -> None:
        store = AromeOmStore(tmp_path / "aromeom")
        work = store.work_dir(int(RUN.timestamp()))
        now = (RUN + timedelta(hours=9)).timestamp()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:

            async def one_pass() -> list[int]:
                collector = AromeOmCollector(client, store, settings_for(tmp_path))  # comme après un redémarrage
                monkeypatch.setattr(collector, "_paced", lambda url, params, timeout: client.get(url, params=params, headers=collector._headers()))
                asked.clear()
                assert await collector.refresh(now) is False
                return list(asked)

            assert await one_pass() == [0, 1, 2, 3]
            assert await one_pass() == []  # rien de nouveau : rien n'est retéléchargé
            (damaged,) = work.glob("*-002.step.npz")
            damaged.write_bytes(damaged.read_bytes()[:500])
            published["until"] = 48
            assert await one_pass() == [2, *range(4, STEPS)]
        assert not list(work.glob("*.step*"))  # le territoire est rangé : ses échéances ne servent plus
        rain = np.load(work / "guadeloupe-martinique.npy")[:, 5, 5, VARIABLES.index("precip_mm")]
        assert np.allclose(rain[2:], 0.5, atol=0.02)  # la différence d'une échéance gardée à une échéance relue

    import asyncio

    asyncio.run(go())


def test_steps_of_different_maps_are_all_read_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from app.collectors import aromeom

    shifted = {"lead": 1}
    asked: list[int] = []
    real = aromeom.extract_step

    def extract(content: bytes, run: datetime, lead: int, territory: aromeom.Territory):  # type: ignore[no-untyped-def]
        steps, crops = real(content, run, lead, territory)
        return steps, {n: replace(c, lat0=c.lat0 + 1.0) if lead == shifted["lead"] else c for n, c in crops.items()}

    def handler(request: httpx.Request) -> httpx.Response:
        lead = int(request.url.params["time"][:3])
        asked.append(lead)
        return httpx.Response(200, content=sp1(lead)) if lead < 3 else httpx.Response(404)

    async def go() -> None:
        monkeypatch.setattr(aromeom, "extract_step", extract)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            collector = AromeOmCollector(client, AromeOmStore(tmp_path / "aromeom"), settings_for(tmp_path))
            monkeypatch.setattr(collector, "_paced", lambda url, params, timeout: client.get(url, params=params))
            work = tmp_path / "work"
            with pytest.raises(ValueError, match="géométrie"):
                await collector._download_territory(RUN, aromeom.TERRITORIES[0], work)
            shifted["lead"] = -1  # le portail donne de nouveau les bonnes cartes
            asked.clear()
            with pytest.raises(RunIncompleteError):
                await collector._download_territory(RUN, aromeom.TERRITORIES[0], work)
            assert asked == [0, 1, 2, 3]

    asyncio.run(go())


def test_the_wait_after_a_failure_starts_when_the_pass_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    elapsed = {"s": 0.0}

    async def slow_failure(now: float) -> bool:
        elapsed["s"] += 1200.0  # vingt minutes de téléchargement, puis une échéance absente
        raise RunIncompleteError("échéance 012H pas encore publiée")

    async def go() -> None:
        async with httpx.AsyncClient() as client:
            collector = AromeOmCollector(client, AromeOmStore(tmp_path / "aromeom"), settings_for(tmp_path))
            monkeypatch.setattr(collector, "_fetch_new", slow_failure)
            real = time.monotonic
            monkeypatch.setattr("app.collectors.aromeom.time.monotonic", lambda: real() + elapsed["s"])
            now = (RUN + timedelta(hours=9)).timestamp()
            assert await collector.refresh(now) is False
            assert not collector.due(now + 1260)  # une minute après la fin
            assert collector.due(now + 1200 + RETRY_EVERY_S + 5)

    asyncio.run(go())


def test_route_serves_the_hours_and_refuses_outside_windows_and_without_a_run(tmp_path: Path) -> None:
    cfg = settings_for(tmp_path)
    app = create_app(cfg, httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404))))
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    run = now - timedelta(hours=9)
    run = run.replace(hour=run.hour - run.hour % 6)
    with TestClient(app) as client:
        assert client.get("/v1/overseas", params={"lat": 48.85, "lon": 2.35}).status_code == 404
        window = find_window(*POINT)
        lat, lon = (window.lat[0] + window.lat[1]) / 2, (window.lon[0] + window.lon[1]) / 2
        assert client.get("/v1/overseas", params={"lat": lat, "lon": lon}).status_code == 503
        write_run(app.state.aromeom.store, run, temperature=28.0, rain_hours={14: 1.5})
        reply = client.get("/v1/overseas", params={"lat": lat, "lon": lon})
        assert reply.status_code == 200
        body = reply.json()
        assert body["source_model"] == "meteofrance-arome-om" and body["utc_offset_s"] == -4 * 3600 and body["window"] == "guadeloupe-martinique"
        assert body["attribution"].startswith("Source : Météo-France")
        assert body["steps"][0]["temperature_c"] == pytest.approx(28.0)
        first = datetime.fromisoformat(body["steps"][0]["time"])
        assert first >= now - timedelta(hours=1)
        assert reply.headers["cache-control"] == "public, max-age=900"
        health = client.get("/v1/health").json()
        assert health["sources"]["meteofrance-aromeom"]["status"] == "fresh"
