"""Switch evidence shared by capture hooks and the CPU verdict reader."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import tempfile
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

PREFIXES = ("YUNSHU_", "MLX_", "METAL_", "MTL_", "AGX_")


def secret(name: str) -> bool:
    from yunshu_engine.settings import REGISTRY

    setting = REGISTRY.get(name)
    return (
        setting.secret
        if setting
        else any(
            s in name.upper()
            for s in (
                "TOKEN",
                "KEY",
                "SECRET",
                "PASSWORD",
                "PASSWD",
                "CREDENTIAL",
                "BEARER",
                "AUTH",
            )
        )
    )


def salt(root: Path) -> str:
    """One random salt per capture cache, shared by arms, shards and later runs."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "_switch_salt"
    if path.is_file():
        path.chmod(0o600)
        return path.read_text().strip()
    fd, temporary = tempfile.mkstemp(prefix=".switch-salt-", dir=root)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_hex(32))
        with suppress(FileExistsError):
            os.link(
                temporary, path
            )  # publish complete content without replacing another job's salt
        return path.read_text().strip()
    finally:
        os.unlink(temporary)


def record(name: str, value: str, salt: str) -> str | dict:
    if not secret(name):
        return value
    digest = hmac.new(
        salt.encode(), (name + "\0" + value).encode(), hashlib.sha256
    ).hexdigest()
    return {"set": True, "hmac_sha256": digest}


def snapshot(env: Mapping[str, str], salt: str) -> dict:
    return {
        k: record(k, v, salt) for k, v in sorted(env.items()) if k.startswith(PREFIXES)
    }


def matches(name: str, value: str, got, key: str = "") -> bool:
    if isinstance(got, dict) and not key:
        return False
    return record(name, value, key) == got


def display(name: str, value) -> str:
    """Never echo a credential, including one from a legacy plaintext record."""
    return ("<set>" if value is not None else "<unset>") if secret(name) else str(value)


def settings_snapshot(salt: str) -> dict:
    """Raw effective values, including CLI overrides and defaults absent from os.environ."""
    from yunshu_engine import settings

    out = {}
    for name in settings.REGISTRY:
        text, _ = settings.raw(name)
        if text is None:
            value = settings.get(name)
            if value is None:
                out[name] = None
                continue
            if isinstance(value, bool):
                text = str(int(value))
            elif isinstance(value, (list, tuple)):
                text = ",".join(map(str, value))
            elif isinstance(value, dict):
                text = json.dumps(value)
            else:
                text = str(value)
        out[name] = record(name, text, salt)
    return out
