"""Tuiles PNG Web Mercator de la pluie dans l'heure PIAF (+5 à +60 min) et routes FastAPI associées.

Aucun appel réseau : la grille PIAF est construite en mémoire avec la géométrie réelle relevée le 17/11/2026
(1651 x 1051 nœuds, pas de 0,01°, 41° N à 51,5° N, -6° E à 10,5° E).
"""

from __future__ import annotations

import math
import struct
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.collectors.grib2 import LatLonGrid
from app.collectors.meteofrance import PIAF_STEP_SECONDS, PiafRun, piaf_coverage_id, piaf_run_candidates
from app.config import Settings
from app.main import create_app
from app.piaf_grid import classify_mm_5min, grid_bounds, piaf_tile_png
from app.radar_grid import PALETTE, TILE, TRANSPARENT_TILE, legend
from tests.piaf_grib import PIAF_NI, PIAF_NJ, piaf_filled

RUN_TIME = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
PARIS = (48.8566, 2.3522)


def read_png(png: bytes) -> np.ndarray:
    """Décode les indices de palette d'un PNG 8 bits indexé + tRNS et vérifie ses sommes CRC."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, size = 8, b"", None
    plte = b""
    trns = b""
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        kind, body = png[pos + 4 : pos + 8], png[pos + 8 : pos + 8 + length]
        expected_crc = struct.unpack(">I", png[pos + 8 + length : pos + 12 + length])[0]
        assert zlib.crc32(kind + body) & 0xFFFFFFFF == expected_crc
        if kind == b"IHDR":
            size = struct.unpack(">II", body[:8])
            assert body[8:10] == bytes([8, 3])
        elif kind == b"PLTE":
            plte = body
        elif kind == b"tRNS":
            trns = body
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    assert size is not None
    assert len(plte) == len(PALETTE) * 3
    assert len(trns) == len(PALETTE) and trns[0] == 0
    width, height = size
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, width + 1)
    assert not rows[:, 0].any()
    return rows[:, 1:]


def place_in_tile(lat: float, lon: float, z: int) -> tuple[int, int, int, int]:
    """Coordonnées (tx, ty, px, py) d'un point (lat, lon) dans la pyramide Web Mercator."""
    n = 2**z
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return int(fx), int(fy), int((fx % 1) * TILE), int((fy % 1) * TILE)


def make_piaf_grid(rain_at: tuple[float, float] | None = None, mm_5min: float = 0.4, half: int = 3) -> LatLonGrid:
    """Grille PIAF France métropolitaine (lon0=354.0 comme le GRIB2 réel), sèche ou avec une tache de pluie."""
    values = np.zeros((PIAF_NJ, PIAF_NI), dtype=np.float32)
    grid = LatLonGrid(values=values, lat0=41.0, lon0=354.0, dlat=0.01, dlon=0.01)
    if rain_at is not None:
        idx = grid.index(*rain_at)
        assert idx is not None
        j, i = idx
        values[max(0, j - half) : min(PIAF_NJ, j + half + 1), max(0, i - half) : min(PIAF_NI, i + half + 1)] = mm_5min
    return grid


# ------------------------------------------------------------------------------------------------ géométrie & classes


def test_grid_bounds_normalizes_grib2_360_longitude() -> None:
    grib_grid = make_piaf_grid()
    assert grid_bounds(grib_grid) == (-6.0, 41.0, 10.5, 51.5)
    signed_grid = LatLonGrid(values=grib_grid.values, lat0=41.0, lon0=-6.0, dlat=0.01, dlon=0.01)
    assert grid_bounds(signed_grid) == (-6.0, 41.0, 10.5, 51.5)


def test_classify_mm_5min_matches_radar_thresholds_and_discards_invalid() -> None:
    # 1 mm en 5 min = 12 mm/h
    samples = np.array(
        [[0.0, 0.005, 0.01, 0.05, 0.1, 0.2, 0.4, 1.0, 2.0, 3.0, 6.0, -1.0, 600.0, np.nan, np.inf]],
        dtype=np.float32,
    )
    assert classify_mm_5min(samples).tolist() == [[0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0, 0]]


# ------------------------------------------------------------------------------------------------ rendu tuiles


@pytest.mark.parametrize("zoom", [3, 5, 6, 7, 8, 9, 10])
def test_piaf_tile_places_rain_accurately_across_zooms(zoom: int) -> None:
    # 0,4 mm en 5 min = 4,8 mm/h -> classe 5 (>= 4,0 et < 8,0 mm/h)
    grid = make_piaf_grid(rain_at=PARIS, mm_5min=0.4, half=4)
    tx, ty, px, py = place_in_tile(*PARIS, zoom)
    png = piaf_tile_png(grid, zoom, tx, ty)
    assert png != TRANSPARENT_TILE and len(png) < 20_000
    image = read_png(png)
    assert image.shape == (TILE, TILE)
    assert image[py, px] == 5


def test_piaf_tile_keeps_small_shower_visible_when_zoomed_out() -> None:
    # Une petite cellule orageuse de 2 x 2 km (classe 7 : 2,0 mm en 5 min = 24 mm/h) reste visible au zoom 4 et 5.
    grid = make_piaf_grid(rain_at=PARIS, mm_5min=2.0, half=1)
    for zoom in (4, 5):
        tx, ty, px, py = place_in_tile(*PARIS, zoom)
        image = read_png(piaf_tile_png(grid, zoom, tx, ty))
        assert image[py, px] == 7


def test_piaf_tile_rain_does_not_leak_to_distant_pixels() -> None:
    grid = make_piaf_grid(rain_at=PARIS, mm_5min=0.4, half=3)
    tx, ty, _, _ = place_in_tile(*PARIS, 9)
    image = read_png(piaf_tile_png(grid, 9, tx, ty))
    assert 0 < (image == 5).sum() < TILE * TILE // 4
    assert image[0, 0] == 0 or image[TILE - 1, TILE - 1] == 0


def test_piaf_tile_is_transparent_when_dry_or_outside_bounds() -> None:
    wet = make_piaf_grid(rain_at=PARIS, mm_5min=1.0, half=5)
    # Pacifique, Amérique du Nord et sud de l'Espagne (hors boîte [-6, 41, 10.5, 51.5])
    assert piaf_tile_png(wet, 8, 0, 0) == TRANSPARENT_TILE
    ny_x, ny_y, _, _ = place_in_tile(40.71, -74.0, 8)
    assert piaf_tile_png(wet, 8, ny_x, ny_y) == TRANSPARENT_TILE
    malaga_x, malaga_y, _, _ = place_in_tile(36.7, -4.4, 8)
    assert piaf_tile_png(wet, 8, malaga_x, malaga_y) == TRANSPARENT_TILE

    dry = make_piaf_grid(rain_at=None)
    tx, ty, _, _ = place_in_tile(*PARIS, 8)
    assert piaf_tile_png(dry, 8, tx, ty) == TRANSPARENT_TILE


def test_piaf_tile_rejects_out_of_range_zoom_and_coords() -> None:
    grid = make_piaf_grid()
    for z, x, y in ((2, 0, 0), (11, 0, 0), (8, -1, 0), (8, 256, 0), (8, 0, -1), (8, 0, 256)):
        with pytest.raises(ValueError):
            piaf_tile_png(grid, z, x, y)


def _png_chunks(png: bytes) -> dict[bytes, bytes]:
    chunks: dict[bytes, bytes] = {}
    pos = 8
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        kind, body = png[pos + 4 : pos + 8], png[pos + 8 : pos + 8 + length]
        chunks[kind] = body
        pos += 12 + length
    return chunks


@pytest.mark.parametrize("zoom", [7, 8, 10])
def test_piaf_tile_bilinear_smooths_sharp_step_at_fine_zooms(zoom: int) -> None:
    values = np.zeros((PIAF_NJ, PIAF_NI), dtype=np.float32)
    idx = make_piaf_grid().index(*PARIS)
    assert idx is not None
    j, i = idx
    # Une marche franche du sec (0) à la forte pluie (2,0 mm en 5 min = 24 mm/h, classe 7) au milieu de Paris.
    values[j - 8 : j + 9, i : i + 12] = 2.0
    grid = LatLonGrid(values=values, lat0=41.0, lon0=354.0, dlat=0.01, dlon=0.01)
    tx, ty, _, _ = place_in_tile(*PARIS, zoom)
    png = piaf_tile_png(grid, zoom, tx, ty)
    unique = set(np.unique(read_png(png)).tolist())
    # Le bord se fond par des classes intermédiaires (au nœud le plus proche, il n'y aurait que 0 et 7), sans dépasser la pluie.
    assert 7 in unique and unique & {1, 2, 3, 4, 5, 6}, f"z={zoom} : {unique}"
    assert max(unique) == 7
    # La tuile interpolée reste un PNG 8 bits à palette, avec la même palette et la même transparence.
    chunks = _png_chunks(png)
    assert chunks[b"IHDR"][8:10] == bytes((8, 3))
    assert chunks[b"PLTE"] == b"".join(bytes(c[:3]) for c in PALETTE)
    assert chunks[b"tRNS"] == bytes(c[3] for c in PALETTE)


@pytest.mark.parametrize("zoom", [8, 10])
def test_piaf_tile_handles_nan_invalid_and_grid_borders(zoom: int) -> None:
    # 1) Une grille entièrement invalide (NaN, inf, négatif, > 500 mm) reste transparente.
    bad = np.full((PIAF_NJ, PIAF_NI), np.nan, dtype=np.float32)
    bad[0:100, 0:100] = np.inf
    bad[100:200, 0:100] = -1.0
    bad[200:300, 0:100] = 600.0
    bad_grid = LatLonGrid(values=bad, lat0=41.0, lon0=354.0, dlat=0.01, dlon=0.01)
    tx, ty, _, _ = place_in_tile(*PARIS, zoom)
    assert piaf_tile_png(bad_grid, zoom, tx, ty) == TRANSPARENT_TILE

    # 2) De la pluie (0,4 mm en 5 min, classe 5) contre des nœuds NaN : un NaN compte comme sec. Le bord se fond vers 0 sans
    #    dépasser la classe 5, et le pixel d'un nœud NaN à 3 mailles de la pluie reste sec.
    idx = bad_grid.index(*PARIS)
    assert idx is not None
    j, i = idx
    mixed = np.zeros((PIAF_NJ, PIAF_NI), dtype=np.float32)
    mixed[j - 5 : j + 6, i - 5 : i + 1] = 0.4
    mixed[j - 5 : j + 6, i + 1 : i + 11] = np.nan
    mixed_grid = LatLonGrid(values=mixed, lat0=41.0, lon0=354.0, dlat=0.01, dlon=0.01)
    image = read_png(piaf_tile_png(mixed_grid, zoom, tx, ty))
    unique = set(np.unique(image).tolist())
    assert max(unique) == 5 and unique & {1, 2, 3, 4}, f"z={zoom} : {unique}"
    nx, ny, npx, npy = place_in_tile(41.0 + j * 0.01, -6.0 + (i + 3) * 0.01, zoom)
    assert (nx, ny) == (tx, ty) and image[npy, npx] == 0

    # 3) De la pluie sur les coins sud-ouest (41,0 ; -6,0) et nord-est (51,5 ; 10,5) : le pixel du nœud du coin garde la classe 5
    #    (la demi-maille du bord prend la valeur du bord) et le bord intérieur de la tache se fond.
    corner_vals = np.zeros((PIAF_NJ, PIAF_NI), dtype=np.float32)
    corner_vals[0:3, 0:3] = 0.4
    corner_vals[-3:, -3:] = 0.4
    corner_grid = LatLonGrid(values=corner_vals, lat0=41.0, lon0=354.0, dlat=0.01, dlon=0.01)
    for lat, lon in ((41.0, -6.0), (51.5, 10.5)):
        cx, cy, cpx, cpy = place_in_tile(lat, lon, zoom)
        c_img = read_png(piaf_tile_png(corner_grid, zoom, cx, cy))
        assert c_img.shape == (TILE, TILE)
        assert c_img[cpy, cpx] == 5
        assert set(np.unique(c_img).tolist()) & {1, 2, 3, 4}, f"z={zoom}, coin ({lat}, {lon})"


# ------------------------------------------------------------------------------------------------ routes FastAPI


def api_client(
    tmp_path: Path,
    calls: list[httpx.Request],
    *,
    handler=None,
    api_key: str | None = "secret-mf-token-123",
    **extra_settings: object,
) -> TestClient:
    def default_fail(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500)

    def dispatch(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request)

    settings = Settings(
        METEO_DB_PATH=str(tmp_path / "api.db"),
        METEOFRANCE_API_KEY=api_key,
        **extra_settings,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(dispatch if handler is not None else default_fail))
    return TestClient(create_app(settings=settings, http_client=client))


def make_wcs_handler(
    published: set[str] | None = None,
    *,
    rain_step_seconds: int = 600,
    rain_mm_5min: float = 0.4,
):
    """Gestionnaire WCS PIAF en mémoire : sec partout sauf `rain_step_seconds` à `rain_mm_5min`."""

    def handle(request: httpx.Request) -> httpx.Response:
        coverage = request.url.params["coverageid"]
        if published is not None and coverage not in published:
            return httpx.Response(404, text="<mw:fault/>")
        step = int(next(s for s in request.url.params.get_list("subset") if s.startswith("time("))[5:-1])
        value = rain_mm_5min if step == rain_step_seconds else 0.0
        return httpx.Response(200, content=piaf_filled(value))

    return handle


def test_rain_nowcast_routes_return_503_when_upstream_fails(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    with api_client(tmp_path, calls) as client:
        r_frames = client.get("/v1/rain-nowcast/frames")
        assert r_frames.status_code == 503
        assert r_frames.headers["content-type"].startswith("application/problem+json")

        epoch = int((RUN_TIME + timedelta(minutes=5)).timestamp())
        tx, ty, _, _ = place_in_tile(*PARIS, 8)
        r_tile = client.get(f"/v1/rain-nowcast/tiles/{epoch}/8/{tx}/{ty}.png")
        assert r_tile.status_code == 503
        assert r_tile.headers["content-type"].startswith("application/problem+json")

    assert len(calls) >= 2  # chargement à la demande tenté et mis en échec proprement


def test_rain_nowcast_routes_return_503_without_api_key_or_when_circuit_open(tmp_path: Path) -> None:
    # Sans clé API : 503 immédiat, 0 requête réseau.
    calls_no_key: list[httpx.Request] = []
    tx, ty, _, _ = place_in_tile(*PARIS, 8)
    epoch = int((RUN_TIME + timedelta(minutes=5)).timestamp())
    with api_client(tmp_path / "nokey", calls_no_key, api_key=None) as client:
        assert client.get("/v1/rain-nowcast/frames").status_code == 503
        assert client.get(f"/v1/rain-nowcast/tiles/{epoch}/8/{tx}/{ty}.png").status_code == 503
    assert calls_no_key == []

    # Circuit breaker ouvert : 503 immédiat, 0 requête réseau.
    calls_open: list[httpx.Request] = []
    with api_client(tmp_path / "open", calls_open, METEO_CIRCUIT_FAIL_THRESHOLD=1) as client:
        client.app.state.cache.record_failure("meteofrance-nowcast", "502", fail_threshold=1, cooldown_seconds=300)
        assert client.get("/v1/rain-nowcast/frames").status_code == 503
        assert client.get(f"/v1/rain-nowcast/tiles/{epoch}/8/{tx}/{ty}.png").status_code == 503
    assert calls_open == []


def test_rain_nowcast_frames_loads_piaf_on_cold_start(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    latest_run = piaf_run_candidates(datetime.now(UTC), publish_delay_minutes=10)[0]
    wcs = make_wcs_handler(published={piaf_coverage_id(latest_run)}, rain_step_seconds=600, rain_mm_5min=0.4)

    with api_client(tmp_path, calls, handler=wcs, METEO_PIAF_STEPS=4) as client:
        assert client.app.state.now_collector.current_run() is None

        r_frames = client.get("/v1/rain-nowcast/frames")
        assert r_frames.status_code == 200
        body = r_frames.json()
        assert body["source_model"] == "meteofrance-piaf"
        assert body["run_utc"] == latest_run.strftime("%Y-%m-%dT%H:%M:%SZ")
        assert len(body["frames"]) == 4
        assert len(calls) == 4  # 4 échéances chargées une fois

        # Appels suivants servis depuis la mémoire sans requête réseau.
        assert client.get("/v1/rain-nowcast/frames").status_code == 200
        wet_epoch = body["frames"][1]["epoch"]
        tx, ty, px, py = place_in_tile(*PARIS, 8)
        r_tile = client.get(f"/v1/rain-nowcast/tiles/{wet_epoch}/8/{tx}/{ty}.png")
        assert r_tile.status_code == 200
        assert read_png(r_tile.content)[py, px] == 5
        assert len(calls) == 4


def test_rain_nowcast_tile_loads_piaf_on_cold_start(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    latest_run = piaf_run_candidates(datetime.now(UTC), publish_delay_minutes=10)[0]
    wcs = make_wcs_handler(published={piaf_coverage_id(latest_run)}, rain_step_seconds=600, rain_mm_5min=0.4)

    with api_client(tmp_path, calls, handler=wcs, METEO_PIAF_STEPS=4) as client:
        assert client.app.state.now_collector.current_run() is None
        wet_epoch = int((latest_run + timedelta(minutes=10)).timestamp())
        tx, ty, px, py = place_in_tile(*PARIS, 8)

        r_tile = client.get(f"/v1/rain-nowcast/tiles/{wet_epoch}/8/{tx}/{ty}.png")
        assert r_tile.status_code == 200
        assert r_tile.headers["content-type"] == "image/png"
        assert read_png(r_tile.content)[py, px] == 5
        assert len(calls) == 4


def test_rain_nowcast_tile_refreshes_when_newer_epoch_requested(tmp_path: Path) -> None:
    """Simule un 2e worker uvicorn qui détient encore le run précédent quand le 1er a publié un run plus récent."""
    calls: list[httpx.Request] = []
    latest_run, older_run = piaf_run_candidates(datetime.now(UTC), publish_delay_minutes=10)[:2]
    # La nouvelle échéance (+20 min du nouveau run = step 4, soit 1200 s) contient de la pluie sur Paris.
    wcs = make_wcs_handler(published={piaf_coverage_id(latest_run)}, rain_step_seconds=1200, rain_mm_5min=0.4)

    with api_client(tmp_path, calls, handler=wcs, METEO_PIAF_STEPS=4) as client:
        # Le worker 2 vient tout juste de charger `older_run` (age < TTL : frais, mais en retard d'un run).
        dry = make_piaf_grid(rain_at=None)
        client.app.state.now_collector._run = PiafRun(run=older_run, steps=[dry] * 4)

        newest_epoch = int((latest_run + timedelta(minutes=20)).timestamp())
        assert client.app.state.now_collector._run.step_for_epoch(newest_epoch) is None

        tx, ty, px, py = place_in_tile(*PARIS, 8)
        r_tile = client.get(f"/v1/rain-nowcast/tiles/{newest_epoch}/8/{tx}/{ty}.png")
        assert r_tile.status_code == 200
        assert r_tile.headers["content-type"] == "image/png"
        assert read_png(r_tile.content)[py, px] == 5
        assert client.app.state.now_collector._run.run == latest_run
        assert len(calls) == 4


def test_rain_nowcast_frames_and_tiles_routes(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []
    dry = make_piaf_grid(rain_at=None)
    wet_paris = make_piaf_grid(rain_at=PARIS, mm_5min=0.4, half=4)  # 4,8 mm/h -> classe 5
    steps = [dry, wet_paris, *[dry for _ in range(10)]]

    with api_client(tmp_path, calls) as client:
        client.app.state.now_collector._run = PiafRun(run=RUN_TIME, steps=steps)
        client.app.state.now_collector._clock = (RUN_TIME + timedelta(minutes=12)).timestamp

        r_frames = client.get("/v1/rain-nowcast/frames")
        assert r_frames.status_code == 200
        assert r_frames.headers["cache-control"] == "public, max-age=60"
        body = r_frames.json()
        assert body["source_model"] == "meteofrance-piaf"
        assert body["run_utc"] == "2026-11-22T12:00:00Z"
        assert body["bounds"] == [-6.0, 41.0, 10.5, 51.5]
        assert body["min_zoom"] == 3 and body["max_zoom"] == 10
        assert body["step_seconds"] == PIAF_STEP_SECONDS
        run_epoch = int(RUN_TIME.timestamp())
        assert body["tile_path"] == f"/v1/rain-nowcast/tiles/{{epoch}}/{{z}}/{{x}}/{{y}}.png?run={run_epoch}"
        assert body["legend"] == legend()
        assert "Météo-France" in body["attribution"] and "PIAF" in body["attribution"]
        assert len(body["frames"]) == 12
        assert [f["lead_minutes"] for f in body["frames"]] == [5 * k for k in range(1, 13)]
        assert body["frames"][0]["time_utc"] == "2026-11-22T12:05:00Z"
        assert body["frames"][1]["time_utc"] == "2026-11-22T12:10:00Z"
        assert body["frames"][-1]["time_utc"] == "2026-11-22T13:00:00Z"

        dry_epoch = body["frames"][0]["epoch"]
        wet_epoch = body["frames"][1]["epoch"]
        tx, ty, px, py = place_in_tile(*PARIS, 8)

        # Tuile pluvieuse sur Paris (+10 min), demandée avec le run qui l'a dessinée : immuable
        r_wet = client.get(f"/v1/rain-nowcast/tiles/{wet_epoch}/8/{tx}/{ty}.png?run={run_epoch}")
        assert r_wet.status_code == 200
        assert r_wet.headers["content-type"] == "image/png"
        assert r_wet.headers["cache-control"] == "public, max-age=3600, immutable"
        assert r_wet.headers["x-piaf-run"] == str(run_epoch)
        assert read_png(r_wet.content)[py, px] == 5

        # Sans run, ou avec un autre run : la même image, gardée 60 s seulement (le run suivant redessine cet instant)
        for query in ("", f"?run={run_epoch - 300}", f"?run={run_epoch + 300}"):
            r_other = client.get(f"/v1/rain-nowcast/tiles/{wet_epoch}/8/{tx}/{ty}.png{query}")
            assert r_other.status_code == 200
            assert r_other.headers["cache-control"] == "public, max-age=60"
            assert r_other.headers["x-piaf-run"] == str(run_epoch)
            assert r_other.content == r_wet.content

        # Tuile sèche sur Paris (+5 min) -> transparente
        r_dry = client.get(f"/v1/rain-nowcast/tiles/{dry_epoch}/8/{tx}/{ty}.png")
        assert r_dry.status_code == 200
        assert r_dry.content == TRANSPARENT_TILE

        # Tuile hors de France -> transparente
        r_out = client.get(f"/v1/rain-nowcast/tiles/{wet_epoch}/8/0/0.png")
        assert r_out.status_code == 200
        assert r_out.content == TRANSPARENT_TILE

        # 404 sur epoch absent du run courant (passé, non aligné, ou trop loin dans le futur) -> 0 appel réseau
        assert client.get(f"/v1/rain-nowcast/tiles/{int(RUN_TIME.timestamp())}/8/{tx}/{ty}.png").status_code == 404
        assert client.get(f"/v1/rain-nowcast/tiles/{wet_epoch + 1}/8/{tx}/{ty}.png").status_code == 404
        far_future = int(datetime.now(UTC).timestamp()) + 86400
        far_future -= far_future % PIAF_STEP_SECONDS
        assert client.get(f"/v1/rain-nowcast/tiles/{far_future}/8/{tx}/{ty}.png").status_code == 404

        # 404 sur zoom hors [3, 10] ou coordonnées x/y hors limites -> 0 appel réseau
        assert client.get(f"/v1/rain-nowcast/tiles/{wet_epoch}/2/1/1.png").status_code == 404
        assert client.get(f"/v1/rain-nowcast/tiles/{wet_epoch}/11/0/0.png").status_code == 404
        assert client.get(f"/v1/rain-nowcast/tiles/{wet_epoch}/8/256/0.png").status_code == 404
        assert client.get(f"/v1/rain-nowcast/tiles/{wet_epoch}/8/0/-1.png").status_code == 404

        assert calls == []  # 0 appel réseau tant qu'on ne réclame pas d'échéance plus récente plausible

        # Échéance alignée postérieure au run chargé : tente un rafraîchissement, échoue en amont -> repli 404 propre
        assert client.get(f"/v1/rain-nowcast/tiles/{wet_epoch + 7200}/8/{tx}/{ty}.png").status_code == 404


def _pure_bilinear_piaf_tile(grid: LatLonGrid, z: int, x: int, y: int) -> np.ndarray:
    """Reference fine-zoom bilinear log1p PIAF tile without any isolated-peak promotion."""
    from app.radar_grid import MM_5MIN_TO_MM_H, THRESHOLDS_MM_H, TILE, tile_lonlat

    lon_grid, lat_grid = tile_lonlat(z, x, y)
    nj, ni = grid.values.shape
    grid_west = ((grid.lon0 + 180.0) % 360.0) - 180.0
    fj = (lat_grid[:, 0] - grid.lat0) / grid.dlat
    fi = (lon_grid[0, :] - grid_west) / grid.dlon
    rj = np.flatnonzero((fj >= -0.5) & (fj <= nj - 0.5))
    ci = np.flatnonzero((fi >= -0.5) & (fi <= ni - 0.5))
    out = np.zeros((TILE, TILE), dtype=np.uint8)
    if len(rj) == 0 or len(ci) == 0:
        return out
    fj_sub = np.clip(fj[rj], 0.0, nj - 1.0)
    fi_sub = np.clip(fi[ci], 0.0, ni - 1.0)
    j0 = np.floor(fj_sub).astype(np.int64)
    j1 = np.minimum(j0 + 1, nj - 1)
    i0 = np.floor(fi_sub).astype(np.int64)
    i1 = np.minimum(i0 + 1, ni - 1)
    valid = np.isfinite(grid.values) & (grid.values >= 0.0) & (grid.values <= 500.0)
    mm_h = np.where(valid, grid.values.astype(np.float32) * np.float32(MM_5MIN_TO_MM_H), np.float32(0.0))
    log_v = np.log1p(mm_h * np.float32(10.0))
    wy = (fj_sub - j0).astype(np.float32)[:, None]
    wx = (fi_sub - i0).astype(np.float32)[None, :]
    h0 = log_v[np.ix_(j0, i0)] + wx * (log_v[np.ix_(j0, i1)] - log_v[np.ix_(j0, i0)])
    h1 = log_v[np.ix_(j1, i0)] + wx * (log_v[np.ix_(j1, i1)] - log_v[np.ix_(j1, i0)])
    bilin = h0 + wy * (h1 - h0)
    log_thr = np.log1p(np.asarray(THRESHOLDS_MM_H, dtype=np.float32) * np.float32(10.0))
    out[np.ix_(rj, ci)] = np.searchsorted(log_thr, bilin, side="right").astype(np.uint8)
    return out


def test_isolated_class_9_piaf_node_preserves_peak_with_conical_profile_and_8_neighbor_ridges() -> None:
    from app.piaf_grid import _LOG_THRESHOLDS
    from app.radar_grid import MM_5MIN_TO_MM_H, tile_lonlat

    r_core, r_cone = 0.18, 0.65
    values = np.zeros((PIAF_NJ, PIAF_NI), dtype=np.float32)
    j = round((PARIS[0] - 41.0) / 0.01)
    i = round((PARIS[1] - (-6.0)) / 0.01)
    node_lat, node_lon = 41.0 + j * 0.01, -6.0 + i * 0.01
    peak_val = np.float32(80.0 / 12.0)  # 80 mm/h -> class 9
    peak_log = float(np.log1p(peak_val * np.float32(MM_5MIN_TO_MM_H * 10.0)))
    values[j, i] = peak_val
    grid = LatLonGrid(values=values, lat0=41.0, lon0=354.0, dlat=0.01, dlon=0.01)
    tx, ty, _, _ = place_in_tile(node_lat, node_lon, 10)
    image = read_png(piaf_tile_png(grid, 10, tx, ty))

    # 1. Exact pixel-for-pixel match with the conical convex blend at z=10, preserving rings 6, 7, 8 around 9.
    base_img = _pure_bilinear_piaf_tile(grid, 10, tx, ty)
    lon_grid, lat_grid = tile_lonlat(10, tx, ty)
    dx = np.abs((lon_grid - node_lon) / 0.01)
    dy = np.abs((lat_grid - node_lat) / 0.01)
    dist = np.hypot(dx, dy)
    bilin_log = np.where((dx < 1.0) & (dy < 1.0), (1.0 - dx) * (1.0 - dy) * peak_log, 0.0)
    w = np.clip((r_cone - dist) / (r_cone - r_core), 0.0, 1.0)
    cone_log = np.where(
        bilin_log >= float(_LOG_THRESHOLDS[0]),
        bilin_log + w * (peak_log - bilin_log),
        bilin_log,
    )
    expected = np.searchsorted(_LOG_THRESHOLDS, cone_log.astype(np.float32), side="right").astype(np.uint8)
    assert int((expected == 9).sum()) >= 10
    for ring_cls in (6, 7, 8, 9):
        assert int((image == ring_cls).sum()) > 0, f"missing intermediate PIAF class-{ring_cls} ring around class-9 core"
    adjacent_to_9 = np.unique(np.concatenate([np.roll(image, k, axis=h)[image == 9] for k in (-1, 1) for h in (0, 1)]))
    assert int(adjacent_to_9.min()) >= 7
    assert np.array_equal(image, expected)
    assert np.array_equal(image > 0, base_img > 0)

    # 2. Pixel-step-relative core at z=7 and z=8: >= 99/100 isolated class-9 PIAF nodes hit class 9 without blinking.
    for z in (7, 8):
        zx, zy, _, _ = place_in_tile(*PARIS, z)
        hits = 0
        for dj in range(10):
            for di in range(10):
                pv = np.zeros((PIAF_NJ, PIAF_NI), dtype=np.float32)
                pv[j + dj, i + di] = peak_val
                g_100 = LatLonGrid(values=pv, lat0=41.0, lon0=354.0, dlat=0.01, dlon=0.01)
                peak_seen = max(
                    int(read_png(piaf_tile_png(g_100, z, zx + ox, zy + oy)).max())
                    for ox in (-1, 0, 1)
                    for oy in (-1, 0, 1)
                )
                hits += int(peak_seen == 9)
        assert hits >= 99, f"PIAF z={z} hit rate {hits}/100 < 99/100"

    # 3. Weak isolated class-1 node (0.01 mm / 5 min = 0.12 mm/h) keeps wet surface pixel-for-pixel unchanged at z=7..10.
    weak_grid = make_piaf_grid((48.0, 2.0), 0.01, half=0)
    for z in range(7, 11):
        wx, wy, _, _ = place_in_tile(48.0, 2.0, z)
        wgot = read_png(piaf_tile_png(weak_grid, z, wx, wy))
        wbase = _pure_bilinear_piaf_tile(weak_grid, z, wx, wy)
        assert np.array_equal(wgot, wbase)

    # 4. Grid borders and corners compute distance before coordinate clamping: zero changed pixel beyond _PEAK_CONE_RADIUS.
    for blat, blon in ((48.0, -6.0), (48.0, 10.5), (41.0, 2.0), (51.5, 2.0), (51.5, 10.5)):
        bgrid = make_piaf_grid((blat, blon), 80.0 / 12.0, half=0)
        bx, by, _, _ = place_in_tile(blat, blon, 10)
        bgot = read_png(piaf_tile_png(bgrid, 10, bx, by))
        bbase = _pure_bilinear_piaf_tile(bgrid, 10, bx, by)
        blng, bphi = tile_lonlat(10, bx, by)
        bdist = np.hypot((blng - blon) / 0.01, (bphi - blat) / 0.01)
        assert not np.any((bgot != bbase) & (bdist > r_cone))
        assert np.array_equal(bgot > 0, bbase > 0)

    # 5. Cardinal AND diagonal (45°/135°) 1x3 and 1x10 ridges and intra-class-9 steps (6.00 vs 6.01) stay unpromoted.
    rx, ry, _, _ = place_in_tile(48.0, 2.0, 10)
    for length in (3, 10):
        rgrid = make_piaf_grid()
        rgrid.values[700, 800 : 800 + length] = peak_val
        assert np.array_equal(read_png(piaf_tile_png(rgrid, 10, rx, ry)), _pure_bilinear_piaf_tile(rgrid, 10, rx, ry))
        for sign in (1, -1):
            dgrid = make_piaf_grid()
            for k in range(length):
                dgrid.values[696 + k, 796 + sign * k] = peak_val
            assert np.array_equal(read_png(piaf_tile_png(dgrid, 10, rx, ry)), _pure_bilinear_piaf_tile(dgrid, 10, rx, ry))

    sgrid = make_piaf_grid()
    sgrid.values[:, 800:] = np.float32(6.0)
    sgrid.values[700, 800] = np.float32(6.01)
    assert np.array_equal(read_png(piaf_tile_png(sgrid, 10, rx, ry)), _pure_bilinear_piaf_tile(sgrid, 10, rx, ry))

    # 6. Dry grid stays completely transparent.
    dry = LatLonGrid(values=np.zeros((PIAF_NJ, PIAF_NI), dtype=np.float32), lat0=41.0, lon0=354.0, dlat=0.01, dlon=0.01)
    assert piaf_tile_png(dry, 10, tx, ty) == TRANSPARENT_TILE


@pytest.mark.parametrize("zoom", [7, 8, 9, 10])
def test_a_weak_isolated_piaf_node_never_wets_a_dry_pixel(zoom: int) -> None:
    """Rain is never drawn where none is forecast: the cone around an isolated node raises the pixels that are already wet,
    and leaves the dry ones dry, whatever the class of the node."""
    for mm_h in (0.72, 1.45, 5.7):  # classes 2, 3 and 5
        values = np.zeros((PIAF_NJ, PIAF_NI), dtype=np.float32)
        j = round((PARIS[0] - 41.0) / 0.01)
        i = round((PARIS[1] - (-6.0)) / 0.01)
        values[j : j + 60 : 6, i : i + 90 : 6] = np.float32(mm_h / 12.0)  # isolated nodes, at every offset from the pixels
        grid = LatLonGrid(values=values, lat0=41.0, lon0=354.0, dlat=0.01, dlon=0.01)
        tx, ty, _, _ = place_in_tile(41.0 + (j + 30) * 0.01, -6.0 + (i + 45) * 0.01, zoom)
        image = read_png(piaf_tile_png(grid, zoom, tx, ty))
        plain = _pure_bilinear_piaf_tile(grid, zoom, tx, ty)
        assert int((plain > 0).sum()) > 0
        assert np.array_equal(image > 0, plain > 0), f"the wet surface of {mm_h} mm/h nodes changed at zoom {zoom}"
