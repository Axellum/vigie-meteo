"""Le lancement d'uvicorn dans l'image : la passerelle garde une connexion inactive plus longtemps que ses clients."""

import json
from pathlib import Path


def test_uvicorn_keeps_an_idle_connection_longer_than_its_clients() -> None:
    dockerfile = Path(__file__).resolve().parents[1] / "Dockerfile"
    cmd_lines = [line for line in dockerfile.read_text(encoding="utf-8").splitlines() if line.startswith("CMD ")]
    cmd = json.loads(cmd_lines[-1][len("CMD ") :])
    assert cmd[0] == "uvicorn"
    # Vigie API garde 30 s une connexion à la passerelle : si le serveur la ferme avant, une requête peut partir sur une
    # connexion déjà fermée (5 s par défaut des deux côtés, « Server disconnected without sending a response »).
    assert int(cmd[cmd.index("--timeout-keep-alive") + 1]) > 30


def test_the_position_of_a_request_is_not_written_in_the_log_of_the_container() -> None:
    dockerfile = Path(__file__).resolve().parents[1] / "Dockerfile"
    assert '"--no-access-log"' in dockerfile.read_text(encoding="utf-8")


def _dockerfile_env_vars(dockerfile: Path) -> dict[str, str]:
    """Parse ENV instructions from Dockerfile, joining backslash line continuations."""
    logical_lines: list[str] = []
    current = ""
    for raw_line in dockerfile.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not current and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            current += stripped[:-1] + " "
        else:
            current += stripped
            logical_lines.append(current.strip())
            current = ""
    if current.strip():
        logical_lines.append(current.strip())

    env_vars: dict[str, str] = {}
    for line in logical_lines:
        if not line.startswith("ENV "):
            continue
        for token in line[len("ENV ") :].split():
            if "=" in token:
                key, value = token.split("=", 1)
                env_vars[key] = value.strip("\"'")
    return env_vars


def test_dockerfile_sets_glibc_memory_allocator_tuning() -> None:
    dockerfile = Path(__file__).resolve().parents[1] / "Dockerfile"
    env_vars = _dockerfile_env_vars(dockerfile)
    assert env_vars.get("MALLOC_ARENA_MAX") == "2"
    assert env_vars.get("MALLOC_TRIM_THRESHOLD_") == "131072"
