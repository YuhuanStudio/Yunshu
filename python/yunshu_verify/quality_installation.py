"""Read-only evidence of installed settings a hermetic quality capture did not reproduce."""

from __future__ import annotations

import json
import plistlib
import re
from pathlib import Path
from xml.parsers.expat import ExpatError

from yunshu_engine import paths as engine_paths
from yunshu_engine import settings


def stored(plist: Path | None = None) -> tuple[str, dict[str, str]]:
    """Follow the installed service's --config, then its own state directory; never the shell's config selection."""
    plist = plist or engine_paths.launch_agent_plist()
    if not plist.is_file():
        return "no installed service", {}
    with plist.open("rb") as f:
        service = plistlib.load(f)
    env = service.get("EnvironmentVariables", {})
    home = Path(env.get("HOME", str(Path.home())))
    cwd = Path(service.get("WorkingDirectory", str(home)))

    def expand(value: str) -> Path:
        path = home / value[2:] if value.startswith("~/") else Path(value)
        return path if path.is_absolute() else cwd / path

    state = expand(env["YUNSHU_HOME"]) if env.get("YUNSHU_HOME") else home / ".yunshu"
    config = (
        expand(env["YUNSHU_CONFIG"])
        if env.get("YUNSHU_CONFIG")
        else state / "config.toml"
    )
    args = service.get("ProgramArguments", [])
    for i, arg in enumerate(args):
        if arg in ("--config", "-c") and i + 1 < len(args):
            config = expand(args[i + 1])
        elif arg.startswith("--config="):
            config = expand(arg.split("=", 1)[1])
    values = settings.load_config_file(config) if config.is_file() else {}
    values.update(
        {
            k: v
            for k, v in env.items()
            if k.startswith(("YUNSHU_", "MLX_", "METAL_", "MTL_", "AGX_"))
        }
    )
    return str(config), values


def reportable(name: str, value) -> bool:
    """Only registry scalars with a bounded public vocabulary may reach reports."""
    spec = settings.REGISTRY.get(name)
    if spec is None or spec.secret or not isinstance(value, str):
        return False
    if spec.type == "enum":
        return value in spec.choices
    if spec.type == "bool":
        return value.lower() in {"0", "1", "true", "false", "yes", "no", "on", "off"}
    return spec.type in {"int", "float", "gb"} and bool(
        re.fullmatch(
            r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value
        )
    )


def evidence(
    captures: dict[str, list[Path]], plist: Path | None = None, *, switch_key: str = ""
) -> dict:
    try:
        return _evidence(captures, plist, switch_key=switch_key)
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        ExpatError,
        plistlib.InvalidFileException,
    ) as exc:
        return {"status": "unavailable", "error": type(exc).__name__, "omitted": []}


def _evidence(
    captures: dict[str, list[Path]], plist: Path | None, *, switch_key: str
) -> dict:
    from kldcap import qswitches

    _, values = stored(plist)
    omitted = []
    not_recorded = []
    for arm, roots in captures.items():
        missing = False
        for root in roots:
            for server in sorted(
                {marker.parent for marker in root.glob("*/_done.*.json")}
            ):
                files = sorted(server.glob("_settings*.json"))
                if not files:
                    missing = True
                    continue
                parts = [(f.name, json.loads(f.read_text())) for f in files]
                for part, got in parts:
                    for name, value in sorted(values.items()):
                        if qswitches.matches(name, value, got.get(name), switch_key):
                            continue
                        row = {
                            "arm": arm,
                            "server": server.name,
                            "part": part,
                            "name": name,
                        }
                        if reportable(name, value) and (
                            got.get(name) is None or reportable(name, got.get(name))
                        ):
                            row["stored_value"] = value
                            row["measured_value"] = got.get(name)
                        omitted.append(row)
        if missing:
            not_recorded.append(arm)
    return {"status": "checked", "omitted": omitted, "not_recorded": not_recorded}


def lines(evidence: dict) -> list[str]:
    if evidence["status"] != "checked":
        return ["installed settings: unavailable (" + evidence["error"] + ")"]
    out = ["installed settings:"]
    for arm in evidence.get("not_recorded", []):
        out.append(f"  {arm}: installed settings not recorded")
    grouped: dict[str, list[str]] = {}
    for row in evidence["omitted"]:
        value = (
            f"={row['stored_value']} (measured {row['measured_value']})"
            if "stored_value" in row
            else " differs"
        )
        detail = row["name"] + value
        grouped.setdefault(detail, []).append(
            f"{row['arm']}/{row['server']}/{row['part']}"
        )
    out.extend(
        f"  not reproduced: {', '.join(places)}: {detail}"
        for detail, places in grouped.items()
    )
    if not evidence["omitted"] and not evidence.get("not_recorded"):
        out.append("  no stored setting omitted")
    return out
