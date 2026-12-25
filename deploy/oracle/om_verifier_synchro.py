#!/usr/bin/env python3
"""Veille de la synchro d'Open-Meteo : un dossier ou une variable demandés qui ne reçoivent plus rien.

Pourquoi : le quart d'heure allemand (`dwd_icon_d2_15min`) n'a plus été publié à partir du 30/11/2026, et rien ne l'a
signalé avant le 25/12 : l'API répondait toujours, avec l'heure coupée en quatre à la place.

Règle : pour chacun des cinq conteneurs qui lancent `sync` (un absent est signalé), chaque modèle demandé (son dossier et, s'il existe, `<modèle>_native`, où
`sync` écrit ICON-D2 et ICON-EU) et chaque variable demandée déjà reçue un jour sur ce disque, la date du fichier le plus
récent des deux. Plus vieille qu'OM_VEILLE_MAX_HEURES (48 ; au plus 4 h le 25/12/2026 pour tout ce qui arrive) : alerte.
Une variable jamais reçue n'est pas suivie : beaucoup sont calculées par l'API (vent en vitesse et direction,
température ressentie) ou absentes du modèle.

Lit seulement (docker inspect et les dates des fichiers). Résultat sur la sortie standard, et poussé à Gatus quand
ORACLE_GATUS_PUSH_TOKEN est posé (sonde « Oracle / Synchro Open-Meteo » de vigie-web).

Installé sur Oracle dans /usr/local/sbin, lancé par om-verifier-synchro.timer à 8 h, 14 h et 20 h (voir le README).
"""

import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

MAX_AGE_HOURS = 48
GATUS_URL = "http://127.0.0.1:3001/api/v1/endpoints/oracle_synchro-open-meteo/external"
ERROR_MAX_CHARS = 900  # le message part dans l'adresse de la requête
# Les conteneurs de deploy/oracle/docker-compose.yml qui lancent `sync` : un absent ferait sortir ses modèles de la veille.
CONTENEURS = (
    "open-meteo-sync",
    "open-meteo-sync-ukmo",
    "open-meteo-world-sync",
    "open-meteo-world-sync-lourds",
    "open-meteo-world-sync-pluie",
)

# Arrêtées à la source, sans effet sur ce que Vigie sert (mesuré le 25/12/2026) : (modèle demandé, variable).
ARRETEES = frozenset(
    {
        # Plus de visibilité d'ICON sur les grilles natives : ICON-D2 arrêtée le 06/10/2026, le dossier natif d'ICON
        # Europe ne l'a pas. Le code du temps d'ICON est celui du service météo allemand (brouillard compris) : il
        # n'est pas calculé depuis la visibilité. 100 % des heures sans visibilité, du brouillard servi quand même.
        ("dwd_icon_d2", "visibility"),
        ("dwd_icon_eu", "visibility"),
    }
)


def run(args: list[str]) -> str:
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=60).stdout


def sync_containers(runner=run) -> list[tuple[str, Path | None, list[str], list[str]]]:
    """(nom, dossier de données, modèles, variables) des conteneurs de CONTENEURS qui existent, arrêtés compris."""
    found = []
    for name in CONTENEURS:
        # Rien que la commande et les montages : l'inspection complète contient les variables d'environnement.
        template = '{"cmd":{{json .Config.Cmd}},"mounts":{{json .Mounts}}}'
        try:
            info = json.loads(runner(["docker", "inspect", "--format", template, name]))
        except subprocess.CalledProcessError:
            continue  # absent : signalé par check()
        cmd = info["cmd"] or []
        if len(cmd) < 3 or cmd[0] != "sync":
            continue
        source = next((m["Source"] for m in info["mounts"] if m["Destination"] == "/app/data"), None)
        found.append((name, Path(source) if source else None, cmd[1].split(","), cmd[2].split(",")))
    return found


def newest_file(folder: Path) -> float | None:
    """Date du fichier .om le plus récent d'un dossier de variable, ou None s'il n'y en a pas."""
    try:
        entries = list(os.scandir(folder))
    except (FileNotFoundError, NotADirectoryError):
        return None
    dates = []
    for entry in entries:
        if not entry.name.endswith(".om"):
            continue  # fichier en cours d'écriture
        try:
            dates.append(entry.stat().st_mtime)
        except FileNotFoundError:
            continue  # renommé ou retiré entre la liste et la lecture
    return max(dates, default=None)


def day(timestamp: float) -> str:
    return time.strftime("%d/%m/%Y", time.localtime(timestamp))


def check_model(data: Path, model: str, variables: list[str], now: float, max_age_s: float) -> list[str]:
    folders = [data / model, data / f"{model}_native"]
    received = {}
    for variable in variables:
        dates = [t for folder in folders if (t := newest_file(folder / variable)) is not None]
        if dates:
            received[variable] = max(dates)
    if not received:
        return [f"{model} : rien reçu"]
    watched = {v: t for v, t in received.items() if (model, v) not in ARRETEES}
    stale = {v: t for v, t in watched.items() if now - t > max_age_s}
    if stale and len(stale) == len(watched):
        return [f"{model} : plus rien depuis le {day(max(stale.values()))}"]
    return [f"{model}/{v} : plus rien depuis le {day(t)}" for v, t in sorted(stale.items())]


def check(containers, now: float, max_age_s: float, expected: tuple[str, ...] = CONTENEURS) -> list[str]:
    present = {name for name, *_ in containers}
    problems = [f"{name} : conteneur de synchro introuvable" for name in expected if name not in present]
    for name, data, models, variables in containers:
        if data is None:
            problems.append(f"{name} : pas de dossier de données monté")
            continue
        for model in models:
            problems += check_model(data, model, variables, now, max_age_s)
    return problems


def push(token: str, problems: list[str]) -> None:
    query = urllib.parse.urlencode(
        {"success": "false" if problems else "true", "error": "; ".join(problems)[:ERROR_MAX_CHARS]}
    )
    request = urllib.request.Request(f"{GATUS_URL}?{query}", method="POST", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request, timeout=15):
        pass


def main() -> int:
    max_age_h = float(os.environ.get("OM_VEILLE_MAX_HEURES") or MAX_AGE_HOURS)
    try:
        containers = sync_containers()
        problems = check(containers, time.time(), max_age_h * 3600)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
        containers, problems = [], [f"vérification impossible : {type(error).__name__}"]
    if problems:
        print("\n".join(problems))
    else:
        models = sum(len(c[2]) for c in containers)
        print(f"synchro à jour : {models} modèles, rien de plus vieux que {max_age_h:g} h")
    token = os.environ.get("ORACLE_GATUS_PUSH_TOKEN")
    if token:
        push(token, problems)
    return 0


if __name__ == "__main__":
    sys.exit(main())
