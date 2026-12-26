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

# The APC disk tier is on by default; a measurement about the engine turns it off. The setting was renamed (old prefix YUNSHU_ + VLM_, now
# YUNSHU_APC_DISK) and refequiv drives trees from both sides of the rename: declare both spellings (an unregistered YUNSHU_* name is ignored with
# a warning). The old spelling is built from parts on purpose: tool code for pre-rename trees, not a setting of this tree.
OLD_PREFIX = "YUNSHU_" + "VLM_"
APC_DISK_OFF = {OLD_PREFIX + "APC_DISK": "0", "YUNSHU_APC_DISK": "0"}
# what changes a server's arithmetic or batching from outside: MLX and the Metal driver read these once, at the first GPU op
SWITCH_PREFIXES = ("YUNSHU_", "MLX_", "METAL_", "MTL_", "AGX_")
DROP_PREFIXES = ("ANTHROPIC_", "OPENAI_", "CLAUDE", "CODEX", *SWITCH_PREFIXES)


def scrub(
    declared: Mapping[str, str] | None = None,
    base: Mapping[str, str] | None = None,
    home: str | None = None,
) -> tuple[dict[str, str], str]:
    """``(environment, home)``: ``declared`` is the only YUNSHU_* (and other) content added to the cleaned copy of ``base``."""
    base = dict(os.environ if base is None else base)
    env = {k: v for k, v in base.items() if not k.startswith(DROP_PREFIXES)}
    real_hf = base.get("HF_HOME") or os.path.join(
        base.get("HOME", os.path.expanduser("~")), ".cache", "huggingface"
    )
    home = home or tempfile.mkdtemp(prefix="verify-hermetic-")
    env.update(
        {
            "HOME": home,
            "HF_HOME": real_hf,
            "HF_HUB_OFFLINE": "1",
            "NO_PROXY": "127.0.0.1",
        }
    )
    env.update({k: str(v) for k, v in (declared or {}).items()})
    return env, home


def server_env(home: str, declared: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment of a measured server: what launchd gives the installed one (``service.launch_env``), and nothing of the shell or the tool that starts
    it. ``home``: a directory of the measurement; the state folder lies in it, never where ``YUNSHU_HOME`` of the shell points (the user's settings would be read and the
    user's folder written). From 12-23 to 12-25 every capture server had ``MLX_ENABLE_TF32=0``, set by an import of this tool, and computed otherwise than production."""
    from yunshu_cli import service

    own = ("USER", "LOGNAME", "SHELL", "TMPDIR", "LANG")
    keep = {
        k: v
        for k, v in os.environ.items()
        # gpuq finds what a job left behind by its own variables
        if k in own or k.startswith("GPUQ_")
    }
    env = {**keep, **service.launch_env(), "HF_HUB_OFFLINE": "1", "NO_PROXY": "127.0.0.1"}  # fmt: skip
    env["HOME"] = home
    env.pop("YUNSHU_HOME", None)
    env.update({k: str(v) for k, v in (declared or {}).items()})
    return env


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
