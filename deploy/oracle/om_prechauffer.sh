#!/usr/bin/env bash
# Préchauffage d'Open-Meteo (France + variables cœur ECMWF monde) : met en mémoire, dans le cache de chaque API
# (open-meteo-api et, si démarré, open-meteo-world), les morceaux réécrits depuis OM_PRECHAUFFE_HEURES heures
# (48 par défaut : les 24 dernières heures et toute la prévision).
#
# Pourquoi : la synchro écrit les fichiers dans son propre conteneur (limite 1,5 Go), leur cache s'en va vite, et le
# premier point demandé ensuite lit le disque (~50 Mo/s).
# - France (AROME HD, 15 min, AROME 2,5 km, ARPEGE : ~3,9 Go mesurés le 05/12/2026) : 40 points neufs en 8 ms de
#   médiane au lieu de 293 ms (24/11/2026). La mer (MFWAM) répondait déjà en 2,5 ms à froid et n'est pas préchauffée.
# - Monde ECMWF IFS (20 variables = ~24,9 Go au total, trop grand pour le cgroup 9 Go d'open-meteo-world) : seules les
#   variables cœur réellement lues par Vigie sont préchauffées, triées par récence et plafonnées à OM_PRECHAUFFE_ECMWF_MAX_GO
#   (5,5 Go par défaut ; ~5,1 Go mesurés le 05/12/2026), à priorité CPU/IO basse (nice/ionice) pour ne pas ralentir l'API.
#
# Lancé DANS chaque conteneur API (docker exec) : le cache est compté dans son cgroup (6 Go France, 9 Go monde).
# Les fichiers sont vraiment lus (posix_fadvise(WILLNEED) n'en chargeait qu'un tiers, essayé le 24/11/2026) ;
# relire ce qui est déjà en mémoire ne coûte qu'une copie (~1 s pour 5 Go). Lancé toutes les 15 minutes par
# om-prechauffer.timer (voir le README).
set -euo pipefail

CONTENEUR="${OM_PRECHAUFFE_CONTENEUR:-open-meteo-api}"
HEURES="${OM_PRECHAUFFE_HEURES:-48}"
MODELES="${OM_PRECHAUFFE_MODELES:-meteofrance_arome_france_hd meteofrance_arome_france_hd_15min meteofrance_arome_france0025 meteofrance_arpege_europe}"

MONDE="${OM_PRECHAUFFE_MONDE:-1}"
CONTENEUR_MONDE="${OM_PRECHAUFFE_MONDE_CONTENEUR:-open-meteo-world}"
ECMWF_HEURES="${OM_PRECHAUFFE_ECMWF_HEURES:-48}"
ECMWF_MAX_GO="${OM_PRECHAUFFE_ECMWF_MAX_GO:-5.5}"
ECMWF_VARIABLES="${OM_PRECHAUFFE_ECMWF_VARIABLES:-temperature_2m temperature_2m_max temperature_2m_min precipitation showers snowfall_water_equivalent pressure_msl}"

# Script Python exécuté dans le conteneur :
# argv: <racine> <heures> <max_go (0 = sans plafond)> <dossier_relatif> [...]
read -r -d '' PY_PREWARM <<'PY' || true
import os, sys, time

racine = sys.argv[1]
heures = float(sys.argv[2])
max_go = float(sys.argv[3])
cibles = sys.argv[4:]
depuis = time.time() - heures * 3600
max_octets = int(max_go * 1e9) if max_go > 0 else 0

candidats = []
for cible in cibles:
    base = os.path.join(racine, cible)
    if not os.path.isdir(base):
        continue
    for dossier, _, fichiers in os.walk(base):
        for nom in fichiers:
            if not (nom.startswith("chunk_") and nom.endswith(".om")):
                continue
            chemin = os.path.join(dossier, nom)
            try:
                st = os.stat(chemin)
            except OSError:
                continue
            if st.st_mtime < depuis:
                continue
            candidats.append((st.st_mtime, st.st_size, chemin))

# Les morceaux les plus récents d'abord : en cas de plafond, le run qui vient d'arriver est prioritaire.
candidats.sort(key=lambda item: item[0], reverse=True)

n = taille = ignores = 0
debut = time.monotonic()
tampon = bytearray(16 * 1024 * 1024)
for _, octets, chemin in candidats:
    if max_octets and taille + octets > max_octets:
        ignores += 1
        continue
    try:
        with open(chemin, "rb", buffering=0) as f:
            while f.readinto(tampon):
                pass
    except OSError:
        continue
    n += 1
    taille += octets

suffixe = f", {ignores} ignorés (plafond {max_go:g} Go)" if max_octets else ""
print(f"{n} morceaux, {taille / 1e9:.2f} Go lus en {time.monotonic() - debut:.1f} s{suffixe}")
PY

prechauffer_conteneur() {
    local conteneur="$1"
    local etiquette="$2"
    local heures="$3"
    local max_go="$4"
    shift 4
    [ $# -ge 1 ] || return 0
    # Priorité basse dans le conteneur (ionice best-effort 7 + nice 10, repli gracieux si ionice indisponible).
    local sortie
    sortie=$(docker exec "$conteneur" sh -c '
        code="$1"; shift
        if command -v ionice >/dev/null 2>&1 && ionice -c 2 -n 7 true 2>/dev/null; then
            exec ionice -c 2 -n 7 nice -n 10 python3 -I -c "$code" "$@"
        fi
        exec nice -n 10 python3 -I -c "$code" "$@"
    ' _ "$PY_PREWARM" "/app/data" "$heures" "$max_go" "$@")
    echo "${etiquette} : ${sortie}"
}

# 1. France (open-meteo-api)
# shellcheck disable=SC2086  # MODELES : une liste séparée par des espaces, volontairement découpée
prechauffer_conteneur "$CONTENEUR" "$CONTENEUR" "$HEURES" "0" $MODELES

# 2. Monde — variables cœur ECMWF IFS (open-meteo-world, si le profil monde tourne)
if [ "$MONDE" = "1" ] && [ "$(docker inspect -f '{{.State.Running}}' "$CONTENEUR_MONDE" 2>/dev/null || echo false)" = "true" ]; then
    ecmwf_cibles=()
    for var in $ECMWF_VARIABLES; do
        ecmwf_cibles+=("ecmwf_ifs/${var}")
    done
    prechauffer_conteneur "$CONTENEUR_MONDE" "${CONTENEUR_MONDE} (ecmwf_ifs)" "$ECMWF_HEURES" "$ECMWF_MAX_GO" "${ecmwf_cibles[@]}"
fi
