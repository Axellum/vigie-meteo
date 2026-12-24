#!/usr/bin/env bash
# Prépare une machine Linux neuve pour ce dépôt : session cloud de Claude Code (Ubuntu 24.04) ou conteneur.
# Se relance sans risque : ce qui est installé et n'a pas changé depuis est sauté. Au moindre doute :
# rm -rf .venv, puis relancer.
#
#   bash scripts/cloud_setup.sh    la passerelle, ses tests et ruff, dans .venv/
#
# Sites joints : PyPI, et l'archive d'Ubuntu si la machine n'a ni Python 3.12 ni 3.13.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Les versions que la CI essaie, capables de créer un venv (Ubuntu livre ensurepip à part).
find_python() {
  local candidate
  for candidate in python3.13 python3.12 python3; do
    if "$candidate" -c 'import sys, ensurepip; sys.exit(not (3, 12) <= sys.version_info < (3, 14))' 2>/dev/null; then
      echo "$candidate"
      return
    fi
  done
}

if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
  python=$(find_python)
  if [ -z "$python" ]; then
    sudo=""
    [ "$(id -u)" = 0 ] || sudo=sudo
    $sudo apt-get update -q
    $sudo apt-get install -qy python3.12 python3.12-venv
    python=python3.12
  fi
  "$python" -m venv --clear .venv
fi

stamp=.venv/.cloud-setup
wanted=$(cat requirements.txt pyproject.toml scripts/cloud_setup.sh | sha256sum)
if [ "$(cat "$stamp" 2>/dev/null)" = "$wanted" ]; then
  echo ".venv : rien à faire"
else
  rm -f "$stamp" # une installation coupée ne doit pas passer pour la précédente
  .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt -e ".[dev]"
  echo "$wanted" >"$stamp"
  echo ".venv : installé"
fi
