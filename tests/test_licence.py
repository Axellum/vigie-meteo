"""La licence du code : le fichier, le paquet et l'API disent la même chose, et l'API dit où est son code (AGPL, article 13)."""

from pathlib import Path

from app import LICENCE, SOURCE_CODE_URL
from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]


def test_le_fichier_et_le_paquet_disent_la_meme_licence() -> None:
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in (ROOT / "LICENSE").read_text(encoding="utf-8").splitlines()[0]
    assert f'license = "{LICENCE}"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_l_api_dit_ou_est_son_code() -> None:
    info = create_app().openapi()["info"]
    assert SOURCE_CODE_URL in info["description"] and info["license"]["identifier"] == LICENCE
