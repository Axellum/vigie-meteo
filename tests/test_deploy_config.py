"""Static regression checks for Oracle deployment configuration and defaults (stdlib-only)."""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAFE_PORT_BIND_RE = re.compile(
    r"^(?:127\.0\.0\.1|\$\{METEO_BIND_IP:-127\.0\.0\.1\}):\d+:\d+(?:/(?:tcp|udp))?$"
)
DIGEST_IMAGE_RE = re.compile(
    r"^(?:\$\{OPEN_METEO_IMAGE:-)?ghcr\.io/open-meteo/open-meteo@sha256:[0-9a-f]{64}\}?$"
)
MEMORY_RE = re.compile(r"^(\d+(?:\.\d+)?)([KMG])i?B?$", re.IGNORECASE)
PINNED_REQ_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:\[[A-Za-z0-9_,.-]+\])?==[A-Za-z0-9_.+!-]+$")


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


def _parse_compose_services(compose_path: Path) -> dict[str, dict[str, str]]:
    """Extract top-level service fields (image, memory, cpus) without PyYAML."""
    services: dict[str, dict[str, str]] = {}
    in_services = False
    services_indent: int | None = None
    current_service: str | None = None
    service_indent: int | None = None
    in_limits = False
    limits_indent: int | None = None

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
            in_limits = False
            limits_indent = None
            continue

        if not in_services:
            continue

        if services_indent is not None and indent > services_indent and (
            service_indent is None or indent <= service_indent
        ):
            if stripped.endswith(":") and not stripped.startswith("-"):
                current_service = stripped[:-1].strip()
                service_indent = indent
                services.setdefault(current_service, {})
                in_limits = False
                limits_indent = None
                continue

        if current_service is None or service_indent is None:
            continue

        if indent <= service_indent:
            in_limits = False
            limits_indent = None
            continue

        if stripped == "limits:":
            in_limits = True
            limits_indent = indent
            continue

        if in_limits and limits_indent is not None and indent <= limits_indent:
            in_limits = False
            limits_indent = None

        if stripped.startswith("image:"):
            val = stripped.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")
            services[current_service]["image"] = val
        elif in_limits and stripped.startswith("memory:"):
            val = stripped.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")
            services[current_service]["memory"] = val
        elif in_limits and stripped.startswith("cpus:"):
            val = stripped.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")
            services[current_service]["cpus"] = val

    return services


def _memory_to_mib(raw: str) -> float:
    match = MEMORY_RE.match(raw.strip())
    assert match is not None, f"Unrecognized memory limit format: {raw!r}"
    value = float(match.group(1))
    unit = match.group(2).upper()
    if unit == "G":
        return value * 1024.0
    if unit == "M":
        return value
    return value / 1024.0


def test_compose_pins_open_meteo_images_by_digest() -> None:
    """No Open-Meteo service may float on :latest; all seven must pin an explicit sha256 digest."""
    compose_path = ROOT / "deploy" / "oracle" / "docker-compose.yml"
    non_comment_lines = [
        line.split("#", 1)[0]
        for line in compose_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert all(":latest" not in line for line in non_comment_lines), (
        "deploy/oracle/docker-compose.yml must not reference :latest"
    )

    services = _parse_compose_services(compose_path)
    om_services = {
        "open-meteo-sync",
        "open-meteo-sync-ukmo",
        "open-meteo",
        "open-meteo-world-sync",
        "open-meteo-world-sync-lourds",
        "open-meteo-world-sync-pluie",
        "open-meteo-world",
    }
    assert om_services.issubset(services)
    for name in om_services:
        image = services[name].get("image", "")
        assert DIGEST_IMAGE_RE.match(image), f"{name} image must pin a sha256 digest, got {image!r}"


def test_compose_memory_limits_stay_within_22_gib_and_syncs_cap_cpus() -> None:
    """Cumulative memory limits across the Oracle stack must stay <= 22 GiB on the 24 GiB host."""
    compose_path = ROOT / "deploy" / "oracle" / "docker-compose.yml"
    services = _parse_compose_services(compose_path)
    expected = {
        "open-meteo-sync",
        "open-meteo-sync-ukmo",
        "open-meteo",
        "open-meteo-world-sync",
        "open-meteo-world-sync-lourds",
        "open-meteo-world-sync-pluie",
        "open-meteo-world",
        "meteo-api",
    }
    assert set(services) == expected

    total_mib = 0.0
    for name, cfg in services.items():
        assert "memory" in cfg, f"{name} must declare deploy.resources.limits.memory"
        total_mib += _memory_to_mib(cfg["memory"])

    assert total_mib <= 22 * 1024, f"Total compose memory limits exceed 22 GiB: {total_mib / 1024:.2f} GiB"

    for sync_name in sorted(name for name in expected if "sync" in name):
        assert "cpus" in services[sync_name], f"{sync_name} must cap CPU usage"
        assert float(services[sync_name]["cpus"]) <= 1.0


def test_france_sync_polls_the_bucket_every_10_minutes() -> None:
    """AROME HD 15 min has one run per hour: a 60-minute poll delayed it by up to an hour (18/12/2026).

    An idle round only lists the bucket; --past-days 2 picks the chunks compared, never re-downloads them.
    """
    compose = (ROOT / "deploy" / "oracle" / "docker-compose.yml").read_text(encoding="utf-8")
    block = compose.split("\n  open-meteo-sync:\n", 1)[1].split("\n  open-meteo:\n", 1)[0]
    words = " ".join(
        line for line in block.splitlines() if not line.strip().startswith("#")
    ).split()
    assert words[words.index("--repeat-interval") + 1] == "10"
    assert words[words.index("--past-days") + 1] == "2"


def test_world_sync_asks_the_icon_d2_quarter_hours_under_their_native_name() -> None:
    """`dwd_icon_d2_15min` has not been published since 30/11/2026: the API then cut each hour of rain in four.

    `sync` adds the native grid of the hourly ICON models by itself, not that of the quarter hours: it has to be named.
    """
    compose = (ROOT / "deploy" / "oracle" / "docker-compose.yml").read_text(encoding="utf-8")
    block = compose.split("\n  open-meteo-world-sync:\n", 1)[1].split("\n  open-meteo-world-sync-lourds:\n", 1)[0]
    words = " ".join(
        line for line in block.splitlines() if not line.strip().startswith("#")
    ).split()
    models = words[words.index("sync") + 1].split(",")
    assert "dwd_icon_d2_native_15min" in models
    assert "dwd_icon_d2_15min" not in models


def test_the_two_models_of_the_shadows_are_copied_alone_and_for_what_these_read_only() -> None:
    """`sync` asks every one of its models for the same variables: next to the others, these two would receive the whole list."""
    compose = (ROOT / "deploy" / "oracle" / "docker-compose.yml").read_text(encoding="utf-8")
    lines = [line for line in compose.splitlines() if not line.strip().startswith("#")]
    asked = [line.split() for line in lines if "ecmwf_aifs025_single" in line or "cmc_gem_gdps_15km" in line]
    assert asked == [["sync", "ecmwf_aifs025_single,cmc_gem_gdps_15km"]]
    block = "\n".join(lines).split("\n  open-meteo-world-sync-pluie:\n", 1)[1].split("\n  open-meteo-world:\n", 1)[0].split()
    assert block[block.index("sync") + 2 : block.index("sync") + 4] == ["precipitation,temperature_2m", "--past-days"]
    assert "${OM_WORLD_DATA:-/mnt/om-monde/data}:/app/data" in block  # the folder the world API reads
    assert block[block.index("profiles:") + 1] == '["monde"]'  # an instance for France alone does not start it
    assert block[block.index("restart:") + 1] == "unless-stopped"
    assert block[block.index("--repeat-interval") + 1] == "60"


def test_the_british_model_is_never_beside_what_best_match_reads() -> None:
    """In the United Kingdom and Ireland, `best_match` of Open-Meteo 1.8.0 puts it before ECMWF: in the world's data it would change
    the weather that is served there. Nobody asks the instance of France for `best_match`."""
    compose = (ROOT / "deploy" / "oracle" / "docker-compose.yml").read_text(encoding="utf-8")
    lines = [line for line in compose.splitlines() if not line.strip().startswith("#")]
    assert [line.split() for line in lines if "ukmo_" in line] == [["sync", "ukmo_global_deterministic_10km"]]
    block = "\n".join(lines).split("\n  open-meteo-sync-ukmo:\n", 1)[1].split("\n  open-meteo-world-sync:\n", 1)[0].split()
    assert block[block.index("sync") + 2 : block.index("sync") + 4] == ["temperature_2m", "--past-days"]
    assert block[block.index("volumes:") + 1 : block.index("command:")] == ["-", "open_meteo_data:/app/data"]
    assert block[block.index("profiles:") + 1] == '["monde"]'
    assert block[block.index("restart:") + 1] == "unless-stopped"
    assert block[block.index("--repeat-interval") + 1] == "60"


def test_the_ground_of_aifs_is_among_the_fixed_files() -> None:
    """AIFS reads the ground of `ecmwf_ifs025`, which no sync brings: without it its temperature stays that of its own grid, for a
    height the answer still says is the one asked."""
    script = (ROOT / "deploy" / "oracle" / "monde_fichiers_fixes.sh").read_text(encoding="utf-8")
    listed = script.split("\nPREFIXES=(\n", 1)[1].split("\n)\n", 1)[0].splitlines()
    assert '"data/ecmwf_ifs025/static/HSURF.om"' in [line.strip() for line in listed]  # the whole line: not one that is commented out


def test_requirements_txt_pins_exact_versions() -> None:
    """Production requirements.txt must pin exact versions (==) for reproducible Docker builds."""
    req_path = ROOT / "requirements.txt"
    entries = [
        line.strip()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert entries, "requirements.txt must not be empty"
    for entry in entries:
        assert PINNED_REQ_RE.match(entry), f"Expected exact == pin in requirements.txt, got {entry!r}"


def test_prewarm_script_and_service_cover_ecmwf_with_io_and_size_caps(tmp_path: Path) -> None:
    """om_prechauffer.sh must warm France + bounded ECMWF core variables with nice/ionice and LF endings."""
    script_path = ROOT / "deploy" / "oracle" / "om_prechauffer.sh"
    raw_bytes = script_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "deploy/oracle/om_prechauffer.sh must use LF line endings"
    text = raw_bytes.decode("utf-8")
    assert "open-meteo-world" in text
    assert "ecmwf_ifs" in text
    assert "OM_PRECHAUFFE_ECMWF_MAX_GO" in text
    assert "ionice -c 2 -n 7" in text
    assert "nice -n 10" in text

    service_text = (ROOT / "deploy" / "oracle" / "om-prechauffer.service").read_text(encoding="utf-8")
    assert "Nice=10" in service_text
    assert "IOSchedulingClass=best-effort" in service_text

    match = re.search(r"read -r -d '' PY_PREWARM <<'PY' \|\| true\n(.*?)\nPY\n", text, re.DOTALL)
    assert match is not None, "Expected embedded PY_PREWARM snippet in om_prechauffer.sh"
    snippet = match.group(1)

    now = time.time()
    var_dir = tmp_path / "ecmwf_ifs" / "temperature_2m"
    var_dir.mkdir(parents=True)
    old_chunk = var_dir / "chunk_1.om"
    older_recent = var_dir / "chunk_2.om"
    newest_chunk = var_dir / "chunk_3.om"
    old_chunk.write_bytes(b"a" * 300)
    older_recent.write_bytes(b"b" * 600)
    newest_chunk.write_bytes(b"c" * 500)
    os.utime(old_chunk, (now - 72 * 3600, now - 72 * 3600))
    os.utime(older_recent, (now - 3600, now - 3600))
    os.utime(newest_chunk, (now - 60, now - 60))

    proc = subprocess.run(
        [sys.executable, "-I", "-c", snippet, str(tmp_path), "48", "0.0000008", "ecmwf_ifs/temperature_2m"],
        capture_output=True,
        text=True,
        check=True,
    )
    # Only the newest 500 B chunk fits under the 800 B budget; older_recent (600 B) is skipped; old_chunk (>48 h) ignored.
    assert "1 morceaux" in proc.stdout, proc.stdout
    assert "1 ignorés" in proc.stdout, proc.stdout
