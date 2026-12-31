"""Hermetic verification processes: a worker or server never reads the user's own Yunshu configuration.

The engine reads ``~/.yunshu/config.toml`` and every ``YUNSHU_*`` environment variable, so a verification process that inherits the caller's
HOME and environment measures the caller's machine (a stale APC-disk key from before the setting rename turned the APC SSD tier on: each worker then hit the
previous worker's checkpoint and the trace showed a difference that was not the change). ``scrub`` builds the environment such a process gets:
a fresh empty HOME (so the user file does not exist), no ``YUNSHU_*`` except what the caller declares, no client credentials, and the real HF
cache pinned so a model that lives there is still found. ``undeclared`` reads back the effective settings of a process and names any whose source
is neither the default nor a declaration.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

# The APC disk tier is on by default; a measurement about the engine turns it off. The setting was renamed (old prefix YUNSHU_ + VLM_, now
# YUNSHU_APC_DISK) and refequiv drives trees from both sides of the rename: declare both spellings (an unregistered YUNSHU_* name is ignored with
# a warning). The old spelling is built from parts on purpose: tool code for pre-rename trees, not a setting of this tree.
OLD_PREFIX = "YUNSHU_" + "VLM_"
APC_DISK_OFF = {OLD_PREFIX + "APC_DISK": "0", "YUNSHU_APC_DISK": "0"}
# what changes a server's arithmetic or batching from outside: MLX and the Metal driver read these once, at the first GPU op
SWITCH_PREFIXES = ("YUNSHU_", "MLX_", "METAL_", "MTL_", "AGX_")
CREDENTIAL_PREFIXES = (
    "ANTHROPIC_",
    "OPENAI_",
    "CLAUDE",
    "CODEX",
    "AWS_",
    "AZURE_",
    "GOOGLE_",
    "GITHUB_",
    "GH_",
    "TAVILY_",
    "BRAVE_",
    "SERPAPI_",
)
DROP_PREFIXES = (*CREDENTIAL_PREFIXES, *SWITCH_PREFIXES)
# Redirects can reach a real credential/config file even with a disposable HOME.
DROP_NAMES = {
    "SSH_AUTH_SOCK",
    "SSH_AGENT_PID",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "NETRC",
    "KUBECONFIG",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "HF_HUB_TOKEN",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
}
_home_marker = "VERIFY_HERMETIC_HOME"


def scrub(
    declared: Mapping[str, str] | None = None,
    base: Mapping[str, str] | None = None,
    home: str | None = None,
    *,
    in_place: bool = False,
    pythonpath: bool = True,
    drop_prefixes: tuple[str, ...] = (),
) -> tuple[dict[str, str], str]:
    """``(environment, home)``: ``declared`` is the only YUNSHU_* (and other) content added to the cleaned copy of ``base``."""
    base = dict(os.environ if base is None else base)
    # Hooked entry points can also be run directly. A child already cleaned by this
    # helper keeps the parent's explicit experiment declarations, but never credentials.
    if in_place and base.get(_home_marker) == base.get("HOME"):
        declared = {
            **{k: v for k, v in base.items() if k.startswith(SWITCH_PREFIXES)},
            **(declared or {}),
        }
        home = home or base["HOME"]
    env = {
        k: v
        for k, v in base.items()
        if not k.startswith((*DROP_PREFIXES, *drop_prefixes))
        and k not in DROP_NAMES
        and not (
            k.endswith(("_TOKEN", "_KEY", "_SECRET", "_CREDENTIALS"))
            and k != "YUNSHU_AUTH_TOKEN"
        )
        and not any(
            word in k.upper()
            for word in (
                "API_KEY",
                "ACCESS_TOKEN",
                "CLIENT_SECRET",
                "PASSWORD",
                "SECRET_KEY",
            )
        )
    }
    real_hf = base.get("HF_HOME") or os.path.join(
        base.get("HOME", os.path.expanduser("~")), ".cache", "huggingface"
    )
    home = home or (declared or {}).get("HOME")
    if home is not None:
        home = str(Path(home).resolve())
        caller = Path(base.get("HOME", os.path.expanduser("~"))).resolve()
        # a caller whose own home is a test's (the helper Mac's runner says so) holds nothing of a person's
        if base.get(_home_marker) not in (home, str(caller)) and (
            Path(home).is_relative_to(caller) or Path(home) in caller.parents
        ):
            raise ValueError("a verification HOME must be a folder of its own")
    home = home or tempfile.mkdtemp(prefix="verify-hermetic-")
    env.update(
        {
            "HOME": home,
            _home_marker: home,
            "HF_HOME": real_hf,
            "HF_HUB_OFFLINE": "1",
            "NO_PROXY": "127.0.0.1",
        }
    )
    env.update({k: str(v) for k, v in (declared or {}).items()})
    # A declaration may select an experiment, never the caller's credentials or MCP.
    env = {
        k: v
        for k, v in env.items()
        if not k.startswith((SWITCH_PREFIXES[0] + "MCP_", *CREDENTIAL_PREFIXES))
        and k not in DROP_NAMES
        and not (
            k.endswith(("_TOKEN", "_KEY", "_SECRET", "_CREDENTIALS"))
            and k != "YUNSHU_AUTH_TOKEN"
        )
        and not any(
            word in k.upper()
            for word in (
                "API_KEY",
                "ACCESS_TOKEN",
                "CLIENT_SECRET",
                "PASSWORD",
                "SECRET_KEY",
            )
        )
    }
    env["HOME"] = home
    env[_home_marker] = home
    if not pythonpath:
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
    state = env.get("YUNSHU_HOME")
    if state and not Path(state).resolve().is_relative_to(Path(home)):
        env.pop("YUNSHU_HOME")
    if in_place:
        os.environ.clear()
        os.environ.update(env)
    return env, home


def server_env(
    home: str | None = None,
    declared: Mapping[str, str] | None = None,
    *,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """A measured server gets launchd's runtime defaults and explicit declarations.

    Legacy scripts build their declarations on ``scrub()[0]`` rather than a copy
    of the shell. HOME may be supplied by that environment or by the run folder;
    YUNSHU_HOME is accepted only inside it. The real model cache stays readable.
    ``base`` accepts an external launcher's environment: switches equal to the
    shell's are inherited, while ``declared`` explicitly selects an experiment.
    """
    from yunshu_cli import service

    own = ("USER", "LOGNAME", "SHELL", "TMPDIR", "LANG")
    keep = {k: v for k, v in os.environ.items() if k in own or k.startswith("GPUQ_")}
    # An external harness may return an already assembled environment. Inherited
    # engine switches are not declarations; explicit caller declarations win.
    external = {
        k: v
        for k, v in (base or {}).items()
        if not k.startswith(SWITCH_PREFIXES) or os.environ.get(k) != v
    }
    declared = {**external, **(declared or {})}
    home = home or declared.pop("HOME", None)
    # An inherited HOME is never a declaration of an isolated run directory.
    if home == os.environ.get("HOME") and os.environ.get(_home_marker) != home:
        home = None
    base = {**keep, "HOME": os.environ.get("HOME", os.path.expanduser("~"))}
    for name in ("HF_HOME", _home_marker):
        if os.environ.get(name):
            base[name] = os.environ[name]
    runtime = dict(service.launch_env())
    runtime.pop("YUNSHU_HOME", None)
    return scrub({**runtime, **declared}, base=base, home=home)[0]


def undeclared(rows: list[dict], declared: Iterable[str] | None = None) -> list[str]:
    """Settings of ``settings.effective`` rows whose value came from the user file or an inherited variable (source ``file`` / ``env``) and that
    the caller did not declare."""
    declared_names = set(declared or ())
    return sorted(
        r["name"]
        for r in rows
        if r["source"] in ("file", "env") and r["name"] not in declared_names
    )


def non_default(rows: list[dict]) -> dict[str, list]:
    """``{name: [value, source]}`` of every setting that is not at its default: recorded in the verdict so a hidden setting shows."""
    return {
        r["name"]: [r["value"], r["source"]] for r in rows if r["source"] != "default"
    }


def main(argv: list[str] | None = None) -> None:
    """Shell entry: explicitly named declarations, then exec under the same environment helper."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", action="append", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("a command after -- is required")
    declared = {k: os.environ[k] for k in args.keep if k in os.environ}
    env = server_env(declared=declared)
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
