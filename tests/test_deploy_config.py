"""Static regression checks for Oracle deployment configuration and defaults (stdlib-only)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAFE_PORT_BIND_RE = re.compile(
    r"^(?:127\.0\.0\.1|\$\{METEO_BIND_IP:-127\.0\.0\.1\}):\d+:\d+(?:/(?:tcp|udp))?$"
)


def _extract_compose_ports(compose_path: Path) -> dict[str, list[str]]:
    """Extract service -> published port strings from a Docker Compose file without PyYAML."""
    ports_by_service: dict[str, list[str]] = {}
    in_services = False
    services_indent: int | None = None
    current_service: str | None = None
    service_indent: int | None = None
    in_ports = False
    ports_indent: int | None = None

    for raw_line in compose_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))

        if indent == 0:
            in_services = stripped == "services:"
            services_indent = indent if in_services else None
            current_service = None
            service_indent = None
            in_ports = False
            ports_indent = None
            continue

        if not in_services:
            continue

        if services_indent is not None and indent > services_indent and (
            service_indent is None or indent <= service_indent
        ):
            if stripped.endswith(":") and not stripped.startswith("-"):
                current_service = stripped[:-1].strip()
                service_indent = indent
                in_ports = False
                ports_indent = None
                continue

        if current_service is None or service_indent is None:
            continue

        if indent <= service_indent:
            in_ports = False
            ports_indent = None
            continue

        if in_ports and ports_indent is not None:
            if indent <= ports_indent and not stripped.startswith("-"):
                in_ports = False
                ports_indent = None
            elif stripped.startswith("-"):
                entry = stripped[1:].split("#", 1)[0].strip().strip("\"'")
                ports_by_service.setdefault(current_service, []).append(entry)
                continue

        if stripped == "ports:":
            in_ports = True
            ports_indent = indent

    return ports_by_service


def test_compose_ports_bind_to_loopback_or_meteo_bind_ip_default_loopback() -> None:
    """All published ports in deploy/oracle/docker-compose.yml must bind to 127.0.0.1 by default."""
    compose_path = ROOT / "deploy" / "oracle" / "docker-compose.yml"
    ports_by_service = _extract_compose_ports(compose_path)

    assert set(ports_by_service) == {"open-meteo", "open-meteo-world", "meteo-api"}
    all_entries = [entry for entries in ports_by_service.values() for entry in entries]
    assert len(all_entries) == 3

    for service, entries in ports_by_service.items():
        for entry in entries:
            assert "0.0.0.0" not in entry, f"{service} must not bind 0.0.0.0: {entry}"
            assert SAFE_PORT_BIND_RE.match(entry), (
                f"{service} port mapping {entry!r} must bind to 127.0.0.1 or ${{METEO_BIND_IP:-127.0.0.1}}"
            )


def test_env_example_keeps_meteo_api_key_empty_by_default() -> None:
    """METEO_API_KEY must stay empty by default so unauthenticated vigie-api callers keep working."""
    env_example = ROOT / ".env.example"
    api_key_values: list[str] = []
    bind_ip_commented = False

    for raw_line in env_example.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("#") and "METEO_BIND_IP=127.0.0.1" in stripped:
            bind_ip_commented = True
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("METEO_API_KEY="):
            api_key_values.append(stripped.split("=", 1)[1].strip())

    assert api_key_values == [""], f"Expected empty METEO_API_KEY default, got {api_key_values!r}"
    assert bind_ip_commented, "Expected commented '# METEO_BIND_IP=127.0.0.1' documentation in .env.example"
