"""Configuration centralisée via variables d'environnement (pydantic-settings).

Les secrets (clés API) ne sont jamais journalisés ni exposés dans les réponses HTTP.
"""

import json
import re
import urllib.parse
from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Paramètres d'exécution de l'API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: str = Field(default="INFO", alias="METEO_LOG_LEVEL")
    db_path: str = Field(default="./meteo_cache.db", alias="METEO_DB_PATH")

    # Sécurité : si défini, exige X-API-Key ou Authorization: Bearer sur les routes protégées.
    api_key: SecretStr | None = Field(default=None, alias="METEO_API_KEY")

    # Open-Meteo (instance locale Docker par défaut, avec repli optionnel)
    open_meteo_base_url: str = Field(default="http://open-meteo:8080", alias="OPEN_METEO_BASE_URL")
    open_meteo_fallback_url: str | None = Field(
        default="https://api.open-meteo.com",
        alias="OPEN_METEO_FALLBACK_URL",
    )

    # Portail API officiel Météo-France : pluie PIAF seulement (vigilances et observations : lues par Vigie elle-même)
    meteofrance_api_key: SecretStr | None = Field(default=None, alias="METEOFRANCE_API_KEY")
    # Pluie dans l'heure : PIAF (Prévision Immédiate Agrégée Fusionnée), WCS GetCoverage.
    # Vérifié le 16/11/2026 : l'hôte est `api.meteofrance.fr` (sur `public-api`, connexion coupée) ;
    # un run toutes les 5 min, publié ~10-13 min après son heure ; échéances de 300 s à 11 700 s ;
    # une requête = une échéance (une plage `time(a,b)` renvoie 404) ; un point `lat(x)&long(y)`
    # renvoie un petit XML GML dont la valeur est le cumul en mm sur 5 min (comparé aux cumuls
    # 6 min des stations DPPaquetObs sous la pluie le même soir). L'ancienne URL
    # `DPPaquetObs/v1/paquet/pluie` n'a jamais existé (404) : `METEOFRANCE_NOWCAST_URL` est ignorée.
    meteofrance_piaf_url: str = Field(
        default="https://api.meteofrance.fr/pro/piaf/1.0/wcs/MF-NWP-HIGHRES-PIAF-001-FRANCE-WCS/GetCoverage",
        alias="METEOFRANCE_PIAF_URL",
    )
    piaf_steps: int = Field(default=12, ge=1, le=39, alias="METEO_PIAF_STEPS")
    piaf_publish_delay_minutes: int = Field(default=10, ge=0, le=60, alias="METEO_PIAF_PUBLISH_DELAY_MINUTES")
    piaf_ttl_seconds: int = Field(default=300, alias="METEO_PIAF_TTL_SECONDS")
    # Sondage léger d'un nouveau run PIAF autour de sa minute attendue (run + délai à run + délai + fenêtre).
    piaf_probe_interval_seconds: int = Field(default=30, ge=15, le=300, alias="METEO_PIAF_PROBE_INTERVAL_SECONDS")
    piaf_probe_window_seconds: int = Field(default=240, ge=60, le=600, alias="METEO_PIAF_PROBE_WINDOW_SECONDS")
    piaf_concurrency: int = Field(default=4, ge=1, le=12, alias="METEO_PIAF_CONCURRENCY")
    # La carte PIAF d'un run (toute la France) reste servie, pendant qu'un run plus récent se télécharge en tâche de
    # fond, tant qu'elle a moins de cet âge ; au-delà, la requête attend le téléchargement (ou bascule en repli).
    piaf_grid_max_stale_seconds: int = Field(default=900, ge=60, alias="METEO_PIAF_GRID_MAX_STALE_SECONDS")
    # Le run PIAF rangé sur disque pour que les deux processus n'en téléchargent qu'un (défaut : `piaf/` à côté de la base SQLite).
    piaf_dir: str | None = Field(default=None, alias="METEO_PIAF_DIR")
    piaf_keep_runs: int = Field(default=2, ge=1, le=12, alias="METEO_PIAF_KEEP_RUNS")

    # Mosaïque radar « lame d'eau » (DPRadar, métropole) : images gardées sur disque pour l'animation et les tuiles.
    radar_enabled: bool = Field(default=True, alias="METEO_RADAR_ENABLED")
    radar_observation_url: str = Field(
        default="https://public-api.meteofrance.fr/public/DPRadar/v1/mosaiques/METROPOLE/observations/LAME_D_EAU",
        alias="METEOFRANCE_RADAR_URL",
    )
    radar_dir: str | None = Field(default=None, alias="METEO_RADAR_DIR")  # défaut : `radar/` à côté de la base SQLite
    radar_keep_minutes: int = Field(default=180, ge=15, le=1440, alias="METEO_RADAR_KEEP_MINUTES")
    # Les mosaïques lues (noms de nos adresses, séparés par des virgules) : la métropole et les trois zones d'outre-mer de DPRadar.
    radar_areas: str = Field(default="france,antilles,reunion,new-caledonia", alias="METEO_RADAR_AREAS")
    # Les zones dont la pluie des îles est prolongée de 30 min par le mouvement des averses (`app/radar_nowcast.py`, aucune
    # requête de plus) : les Antilles seulement (banc du 28/11/2026). Vide = coupé.
    radar_nowcast_areas: str = Field(default="antilles", alias="METEO_RADAR_NOWCAST_AREAS")
    # Growing blur of that nowcast (`BLUR_KM`), off: it helped on mainland France's radar images (MeteoNet, 2018), and is not measured on
    # the West Indies yet.
    radar_nowcast_blur: bool = Field(default=False, alias="METEO_RADAR_NOWCAST_BLUR")
    # Radar hors de France (`app/radar_world.py`, aucune clé) : `europe` = composite OPERA d'EUMETNET (API Open Radar Data de
    # MeteoGate, anonyme, ~650 Mo lus par jour), `north-america` = mosaïque d'ECCC (GeoMet WMS). Vide = coupé.
    radar_world_areas: str = Field(default="europe,north-america", alias="METEO_RADAR_WORLD_AREAS")
    # Gardées moins longtemps que celles de Météo-France : une image de ces zones pèse plus lourd, et la carte n'en montre que 35 min.
    radar_world_keep_minutes: int = Field(default=60, ge=15, le=1440, alias="METEO_RADAR_WORLD_KEEP_MINUTES")
    # Images calculées entre deux images mesurées, une par minute (`app/radar_motion.py`), pour l'animation. 0 = coupé.
    radar_computed: bool = Field(default=True, alias="METEO_RADAR_COMPUTED")
    # Celles de la métropole sont dessinées d'avance à l'arrivée d'une image, des zooms 3 à celui-ci (8 : un pixel y vaut ~400 m, moins
    # qu'une maille du radar). 0 = aucune, elles sont dessinées à la première demande.
    radar_computed_ahead_max_zoom: int = Field(default=8, ge=0, le=10, alias="METEO_RADAR_COMPUTED_AHEAD_MAX_ZOOM")
    # Pluie apprise aux pluviomètres, calculée à chaque image de la métropole et rangée sans être servie (`app/rain_model.py`). 0 = coupé.
    rain_model_shadow: bool = Field(default=False, alias="METEO_RAIN_MODEL_SHADOW")
    rain_model_keep_days: int = Field(default=30, ge=1, le=90, alias="METEO_RAIN_MODEL_KEEP_DAYS")
    opera_api_url: str = Field(default="https://api.meteogate.eu/eu-eumetnet-weather-radar", alias="METEO_OPERA_API_URL")
    geomet_wms_url: str = Field(default="https://geo.weather.gc.ca/geomet", alias="METEO_GEOMET_WMS_URL")

    # AROME-PI (prévision immédiate, WCS `aromepi/1.0`) : grêle, rafales, visibilité et type de précipitation, 24 échéances de 15 min.
    # Un run par heure, publié ~20 min après son heure (relevé le 18/11/2026) ; une échéance par requête (96 requêtes par run).
    aromepi_enabled: bool = Field(default=True, alias="METEO_AROMEPI_ENABLED")
    meteofrance_aromepi_url: str = Field(
        default="https://public-api.meteofrance.fr/public/aromepi/1.0/wcs/MF-NWP-HIGHRES-AROMEPI-001-FRANCE-WCS",
        alias="METEOFRANCE_AROMEPI_URL",
    )
    aromepi_dir: str | None = Field(default=None, alias="METEO_AROMEPI_DIR")  # défaut : `aromepi/` à côté de la base SQLite
    aromepi_publish_delay_minutes: int = Field(default=20, ge=0, le=120, alias="METEO_AROMEPI_PUBLISH_DELAY_MINUTES")
    # Le quota du portail est de 50 requêtes par minute pour toute la clé (PIAF et le radar en prennent aussi) : 20 par minute et par
    # processus, un seul des deux processus télécharge (verrou de fichier).
    aromepi_requests_per_minute: int = Field(default=20, ge=1, le=40, alias="METEO_AROMEPI_REQUESTS_PER_MINUTE")
    aromepi_concurrency: int = Field(default=2, ge=1, le=8, alias="METEO_AROMEPI_CONCURRENCY")
    aromepi_keep_runs: int = Field(default=3, ge=1, le=24, alias="METEO_AROMEPI_KEEP_RUNS")
    # Au-delà de cet âge le dernier run n'est plus servi (il ne couvrirait plus que quelques échéances à venir).
    aromepi_max_age_minutes: int = Field(default=180, ge=30, le=1440, alias="METEO_AROMEPI_MAX_AGE_MINUTES")

    # Prévisions d'ensemble (probabilités) : PE-AROME (`pearome/1.0`, +51 h, runs à 03/09/15/21 h UTC) et PE-ARPEGE (`pearpege/1.0`, un service par
    # membre, +96 h lus, runs à 00/06/12/18 h UTC). Délais de publication à affiner à la mesure ; PE-AROME = 119 requêtes par run, PE-ARPEGE = 140.
    pearome_enabled: bool = Field(default=True, alias="METEO_PEAROME_ENABLED")
    meteofrance_pearome_url: str = Field(
        default="https://public-api.meteofrance.fr/public/pearome/1.0/wcs/MF-NWP-HIGHRES-PEAROME-0025-FRANCE-WCS",
        alias="METEOFRANCE_PEAROME_URL",
    )
    pearome_dir: str | None = Field(default=None, alias="METEO_PEAROME_DIR")  # défaut : `pearome/` à côté de la base SQLite
    pearome_publish_delay_minutes: int = Field(default=120, ge=0, le=720, alias="METEO_PEAROME_PUBLISH_DELAY_MINUTES")
    pearome_requests_per_minute: int = Field(default=12, ge=1, le=30, alias="METEO_PEAROME_REQUESTS_PER_MINUTE")
    pearome_concurrency: int = Field(default=2, ge=1, le=6, alias="METEO_PEAROME_CONCURRENCY")
    pearome_keep_runs: int = Field(default=3, ge=1, le=12, alias="METEO_PEAROME_KEEP_RUNS")
    pearome_max_age_minutes: int = Field(default=840, ge=60, le=2880, alias="METEO_PEAROME_MAX_AGE_MINUTES")
    # Au-delà de `pearome_max_age_minutes` le run n'est plus « frais » (`/v1/health` : `stale`) mais la route `/v1/probabilities` le sert encore, marqué
    # `stale`, jusqu'à cet âge : mieux vaut un run daté, dont les fenêtres déjà passées sont retirées, qu'un 503 qui ouvre le circuit des clients.
    pearome_serve_max_age_minutes: int = Field(default=2160, ge=60, le=4320, alias="METEO_PEAROME_SERVE_MAX_AGE_MINUTES")
    pearp_enabled: bool = Field(default=True, alias="METEO_PEARP_ENABLED")
    meteofrance_pearp_url: str = Field(
        default="https://public-api.meteofrance.fr/public/pearpege/1.0/wcs/MF-NWP-GLOBAL-PEARP{member}-01-EUROPE-WCS",
        alias="METEOFRANCE_PEARP_URL",
    )
    pearp_dir: str | None = Field(default=None, alias="METEO_PEARP_DIR")  # défaut : `pearp/` à côté de la base SQLite
    pearp_publish_delay_minutes: int = Field(default=180, ge=0, le=720, alias="METEO_PEARP_PUBLISH_DELAY_MINUTES")
    pearp_requests_per_minute: int = Field(default=10, ge=1, le=30, alias="METEO_PEARP_REQUESTS_PER_MINUTE")
    pearp_concurrency: int = Field(default=2, ge=1, le=6, alias="METEO_PEARP_CONCURRENCY")
    pearp_keep_runs: int = Field(default=2, ge=1, le=12, alias="METEO_PEARP_KEEP_RUNS")
    pearp_max_age_minutes: int = Field(default=1200, ge=60, le=2880, alias="METEO_PEARP_MAX_AGE_MINUTES")
    pearp_serve_max_age_minutes: int = Field(default=2880, ge=60, le=5760, alias="METEO_PEARP_SERVE_MAX_AGE_MINUTES")  # voir `pearome_serve_max_age_minutes`

    # AROME-OM (PaquetAROME-OM, les cinq modèles d'outre-mer à 0,025°) : température, humidité, vent, rafales, pression, nébulosité et pluie,
    # 49 échéances horaires, 4 runs par jour publiés 6 h 20 à 8 h après leur heure (délai de 8 h 30 : tous les territoires sont alors complets) (relevé le 18/11/2026). Un fichier par échéance et par territoire.
    aromeom_enabled: bool = Field(default=True, alias="METEO_AROMEOM_ENABLED")
    meteofrance_aromeom_url: str = Field(default="https://public-api.meteofrance.fr/previnum/DPPaquetAROME-OM/v1", alias="METEOFRANCE_AROMEOM_URL")
    aromeom_dir: str | None = Field(default=None, alias="METEO_AROMEOM_DIR")  # défaut : `aromeom/` à côté de la base SQLite
    aromeom_publish_delay_minutes: int = Field(default=510, ge=0, le=1440, alias="METEO_AROMEOM_PUBLISH_DELAY_MINUTES")
    aromeom_requests_per_minute: int = Field(default=10, ge=1, le=30, alias="METEO_AROMEOM_REQUESTS_PER_MINUTE")
    aromeom_keep_runs: int = Field(default=2, ge=2, le=6, alias="METEO_AROMEOM_KEEP_RUNS")
    # Au-delà de cet âge le dernier run n'est plus servi.
    aromeom_max_age_minutes: int = Field(default=1200, ge=120, le=2880, alias="METEO_AROMEOM_MAX_AGE_MINUTES")

    # Relevés quotidiens d'une station (DPClim, commande asynchrone puis fichier CSV) : une commande (3 à 4 requêtes) par station et par jour au plus,
    # étalée pour laisser le quota de 50 par minute aux autres sources. Avec deux processus, le plafond réel est le double.
    dpclim_enabled: bool = Field(default=True, alias="METEO_DPCLIM_ENABLED")
    meteofrance_dpclim_url: str = Field(
        default="https://public-api.meteofrance.fr/public/DPClim/v1", alias="METEOFRANCE_DPCLIM_URL"
    )
    dpclim_commands_per_minute: int = Field(default=6, ge=1, le=20, alias="METEO_DPCLIM_COMMANDS_PER_MINUTE")
    # Au-delà de cette attente pour passer devant les autres commandes, la route répond 503 (le client réessaie plus tard).
    dpclim_max_wait_seconds: float = Field(default=10.0, ge=0.0, le=60.0, alias="METEO_DPCLIM_MAX_WAIT_SECONDS")

    # Météo des forêts (DPMeteoForets) : danger de feux par département, J+1 et J+2, publié l'été (juin à septembre) vers 17 h locales.
    # Hors saison le portail répond 404 : ce n'est pas une panne.
    forests_enabled: bool = Field(default=True, alias="METEO_FORESTS_ENABLED")
    meteofrance_forests_url: str = Field(
        default="https://public-api.meteofrance.fr/public/DPMeteoForets/v1", alias="METEOFRANCE_FORESTS_URL"
    )
    forests_poll_minutes: int = Field(default=30, ge=5, le=240, alias="METEO_FORESTS_POLL_MINUTES")
    forests_off_season_poll_minutes: int = Field(
        default=360, ge=30, le=1440, alias="METEO_FORESTS_OFF_SEASON_POLL_MINUTES"
    )

    # Quota du portail Météo-France : 50 requêtes par minute pour la clé, tous produits et tous processus confondus (voir `app/quota.py`).
    # 45 = une marge de 5 ; 0 coupe le limiteur. `reserve` places de la fenêtre restent aux produits qu'un visiteur attend (PIAF, radar,
    # DPClim, forêts) : les produits « en gros » (ensemble, AROME-PI, AROME-OM) n'en prennent que `limit - reserve`.
    meteofrance_quota_per_minute: int = Field(default=45, ge=0, le=50, alias="METEOFRANCE_QUOTA_PER_MINUTE")
    meteofrance_quota_reserve: int = Field(default=15, ge=0, le=40, alias="METEOFRANCE_QUOTA_RESERVE")
    meteofrance_quota_min_gap_ms: int = Field(default=250, ge=0, le=5000, alias="METEOFRANCE_QUOTA_MIN_GAP_MS")
    # Le fichier partagé par les deux processus (défaut : `meteofrance_quota.db` à côté de la base SQLite).
    meteofrance_quota_path: str | None = Field(default=None, alias="METEOFRANCE_QUOTA_PATH")

    # Tuiles PNG (radar et PIAF) sur disque, partagées par les deux processus et gardées après un redémarrage (`app/tile_store.py`) :
    # défaut `tiles/` à côté de la base SQLite. Les zooms 3 à `tiles_prerender_max_zoom` sont dessinés juste après chaque run
    # PIAF et chaque image radar (0, 1 ou 2 = pas de pré-rendu, les tuiles sont alors dessinées et gardées à la première demande).
    tiles_dir: str | None = Field(default=None, alias="METEO_TILES_DIR")
    tiles_prerender_max_zoom: int = Field(default=7, ge=0, le=10, alias="METEO_TILES_PRERENDER_MAX_ZOOM")

    # Durées de vie du cache (TTL en secondes) et fenêtre de tolérance "stale"
    forecast_ttl_seconds: int = Field(default=900, alias="METEO_FORECAST_TTL_SECONDS")
    # `/v1/forecast` (proxy lu par Vigie) : l'Open-Meteo local répond en ~2 ms et le client garde déjà la réponse (15 à 60 min). Défaut 0 :
    # aucune lecture ni écriture dans le cache SQLite, aucune réponse périmée servie en panne (503). Une valeur > 0 (90 était l'ancien défaut)
    # rend le cache SQLite de cette route, avec la réponse périmée servie en panne jusqu'à `max_stale_seconds`.
    proxy_forecast_ttl_seconds: int = Field(default=0, ge=0, alias="METEO_PROXY_FORECAST_TTL_SECONDS")
    nowcast_ttl_seconds: int = Field(default=180, alias="METEO_NOWCAST_TTL_SECONDS")
    max_stale_seconds: int = Field(default=86400, alias="METEO_MAX_STALE_SECONDS")
    # Purge des entrées du cache SQLite plus vieilles que `max_stale_seconds` (elles ne peuvent plus être servies) : toutes les 6 h.
    cache_purge_interval_seconds: int = Field(default=21600, ge=60, alias="METEO_CACHE_PURGE_INTERVAL_SECONDS")

    # Circuit breaker (protection contre les 429 / 502 / timeouts amont)
    circuit_fail_threshold: int = Field(default=3, alias="METEO_CIRCUIT_FAIL_THRESHOLD")
    circuit_cooldown_seconds: int = Field(default=120, alias="METEO_CIRCUIT_COOLDOWN_SECONDS")

    # Délais réseau et User-Agent
    http_timeout_seconds: float = Field(default=8.0, alias="METEO_HTTP_TIMEOUT_SECONDS")
    user_agent: str = Field(default="meteo-france-api/0.1.0 (self-hosted)", alias="METEO_USER_AGENT")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Retourne l'instance unique de configuration (mise en cache)."""
    return Settings()


_HEX_ESCAPE_RE = re.compile(r"(%[0-9A-Fa-f]{2})")
_STARLETTE_PATH_ESCAPE_RE = re.compile(r"([?#\\])")
_STARLETTE_PATH_ESCAPES = {"?": "%3F", "#": "%23", "\\": "%5C"}


def _compile_url_variant_pattern(encoded: str) -> str:
    """Escape a URL-encoded variant while matching %XX hex escapes case-insensitively."""
    return "".join(
        f"(?i:{part})" if _HEX_ESCAPE_RE.fullmatch(part) else re.escape(part)
        for part in _HEX_ESCAPE_RE.split(encoded)
        if part
    )


def _compile_starlette_path_pattern(candidate: str) -> tuple[str, int]:
    """Match Starlette URL.path normalization (? -> %3F, # -> %23, \\ -> %5C) with case-insensitive hex."""
    parts: list[str] = []
    matched_len = 0
    for chunk in _STARLETTE_PATH_ESCAPE_RE.split(candidate):
        if not chunk:
            continue
        escaped = _STARLETTE_PATH_ESCAPES.get(chunk)
        if escaped is not None:
            parts.append(f"(?i:{escaped})")
            matched_len += len(escaped)
        else:
            parts.append(re.escape(chunk))
            matched_len += len(chunk)
    return "".join(parts), matched_len


def redact_secret(text: str, settings: Settings) -> str:
    """Mask any known secret occurrences (raw, stripped, URL-encoded, and escaped variants) in an error or log string."""
    # Map compiled regex fragment -> matched length so longest variants take precedence over substrings.
    patterns: dict[str, int] = {}
    for secret in (settings.api_key, settings.meteofrance_api_key):
        if secret is None:
            continue
        raw = secret.get_secret_value()
        stripped = raw.strip()
        if not stripped:
            continue
        for candidate in (raw, stripped):
            if not candidate:
                continue
            literal_variants = (
                candidate,
                repr(candidate)[1:-1],
                candidate.replace("\\", "\\\\"),
                json.dumps(candidate, ensure_ascii=False)[1:-1],
            )
            for needle in literal_variants:
                if needle:
                    patterns.setdefault(re.escape(needle), len(needle))
            # Cover full encoding, path-safe encoding, Starlette/ASGI pchar normalization, and httpx query (+) encoding.
            url_variants = (
                urllib.parse.quote(candidate, safe=""),
                urllib.parse.quote(candidate),
                urllib.parse.quote(candidate, safe="/:@!$&'()*+,;=-._~"),
                urllib.parse.quote_plus(candidate),
            )
            for encoded in url_variants:
                if encoded:
                    patterns.setdefault(_compile_url_variant_pattern(encoded), len(encoded))
            starlette_pat, starlette_len = _compile_starlette_path_pattern(candidate)
            if starlette_pat:
                patterns.setdefault(starlette_pat, starlette_len)
    if not patterns:
        return text
    ordered = sorted(patterns.items(), key=lambda item: (-item[1], item[0]))
    pattern = re.compile("|".join(pat for pat, _ in ordered))
    return pattern.sub("***REDACTED***", text)
