"""The watch over the Open-Meteo sync (deploy/oracle/om_verifier_synchro.py), on made-up folders: no Docker, no network."""

import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("om_verifier_synchro", ROOT / "deploy" / "oracle" / "om_verifier_synchro.py")
assert SPEC is not None and SPEC.loader is not None
watch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(watch)

NOW = 1_798_200_000.0
MAX_AGE_S = 48 * 3600


def write(data: Path, model: str, variable: str, age_hours: float) -> None:
    folder = data / model / variable
    folder.mkdir(parents=True, exist_ok=True)
    chunk = folder / "chunk_1.om"
    chunk.write_bytes(b"x")
    stamp = NOW - age_hours * 3600
    os.utime(chunk, (stamp, stamp))


def check(data: Path, models: list[str], variables: list[str]) -> list[str]:
    return watch.check([("sync", data, models, variables)], NOW, MAX_AGE_S)


def test_fresh_data_raises_nothing_and_a_variable_never_received_is_not_watched(tmp_path: Path) -> None:
    write(tmp_path, "model_a", "temperature_2m", 3)
    assert check(tmp_path, ["model_a"], ["temperature_2m", "wind_speed_10m"]) == []


def test_one_stale_variable_is_named(tmp_path: Path) -> None:
    write(tmp_path, "model_a", "temperature_2m", 3)
    write(tmp_path, "model_a", "cape", 60)
    assert check(tmp_path, ["model_a"], ["temperature_2m", "cape"]) == [f"model_a/cape : plus rien depuis le {watch.day(NOW - 60 * 3600)}"]


def test_a_model_gone_stale_as_a_whole_makes_one_line(tmp_path: Path) -> None:
    write(tmp_path, "model_a", "temperature_2m", 25 * 24)
    write(tmp_path, "model_a", "cape", 80 * 24)
    assert check(tmp_path, ["model_a"], ["temperature_2m", "cape"]) == [f"model_a : plus rien depuis le {watch.day(NOW - 25 * 24 * 3600)}"]


def test_a_model_that_never_arrived_is_reported(tmp_path: Path) -> None:
    assert check(tmp_path, ["model_a"], ["temperature_2m"]) == ["model_a : rien reçu"]


def test_the_native_folder_of_a_model_counts_and_the_abandoned_one_does_not(tmp_path: Path) -> None:
    write(tmp_path, "dwd_icon_d2", "temperature_2m", 25 * 24)
    write(tmp_path, "dwd_icon_d2_native", "temperature_2m", 3)
    assert check(tmp_path, ["dwd_icon_d2"], ["temperature_2m"]) == []


def test_a_variable_the_new_folder_dropped_is_reported(tmp_path: Path) -> None:
    write(tmp_path, "model_a", "temperature_2m", 25 * 24)
    write(tmp_path, "model_a", "visibility", 25 * 24)
    write(tmp_path, "model_a_native", "temperature_2m", 3)
    assert check(tmp_path, ["model_a"], ["temperature_2m", "visibility"]) == [
        f"model_a/visibility : plus rien depuis le {watch.day(NOW - 25 * 24 * 3600)}"
    ]


def test_what_is_known_to_have_stopped_is_left_alone(tmp_path: Path) -> None:
    write(tmp_path, "dwd_icon_d2", "visibility", 25 * 24)
    write(tmp_path, "dwd_icon_d2_native", "weather_code", 3)
    assert check(tmp_path, ["dwd_icon_d2"], ["weather_code", "visibility"]) == []


def test_missing_containers_and_missing_mount_are_problems() -> None:
    assert watch.check([], NOW, MAX_AGE_S) == ["aucun conteneur de synchro"]
    assert watch.check([("sync", None, ["m"], ["v"])], NOW, MAX_AGE_S) == ["sync : pas de dossier de données monté"]


def test_only_sync_containers_are_read_and_never_their_environment() -> None:
    asked = []
    inspections = {
        "api": {"cmd": ["serve", "--port", "8080"], "mounts": []},
        "sync": {"cmd": ["sync", "a,b", "temperature_2m,cape", "--past-days", "2"], "mounts": [{"Source": "/disk", "Destination": "/app/data"}]},
        "other": {"cmd": None, "mounts": []},
    }

    def runner(args: list[str]) -> str:
        asked.append(args)
        if args[1] == "ps":
            return "\n".join(inspections)
        return json.dumps(inspections[args[-1]])

    assert watch.sync_containers(runner) == [("sync", Path("/disk"), ["a", "b"], ["temperature_2m", "cape"])]
    assert all("Env" not in " ".join(args) for args in asked)


@pytest.mark.parametrize(("problems", "success"), [([], "true"), (["model_a : rien reçu"], "false")])
def test_the_result_is_pushed_to_gatus_with_the_token_in_a_header(monkeypatch, problems, success) -> None:
    sent = []

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(watch.urllib.request, "urlopen", lambda request, timeout: sent.append(request) or Answer())
    watch.push("secret-token", problems)
    (request,) = sent
    assert request.get_method() == "POST"
    assert f"success={success}" in request.full_url
    assert "secret-token" not in request.full_url
    assert request.headers["Authorization"] == "Bearer secret-token"


def test_the_known_stopped_names_are_asked_by_the_compose_file() -> None:
    compose = (ROOT / "deploy" / "oracle" / "docker-compose.yml").read_text(encoding="utf-8")
    asked = set()
    for models, variables in re.findall(r"command: >\s*\n\s*sync (\S+)\s*\n\s*(\S+)", compose):
        asked |= {(model, variable) for model in models.split(",") for variable in variables.split(",")}
    assert asked, "no sync command read from the compose file"
    assert watch.ARRETEES <= asked
