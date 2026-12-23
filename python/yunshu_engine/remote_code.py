# Patches upstream (Apache-2.0): transformers dynamic_module_utils.get_cached_module_file and
# resolve_trust_remote_code (tracked in vendor.json).
"""``YUNSHU_TRUST_REMOTE_CODE`` on every load path.

A checkpoint can ship Python files for its tokenizer, processor or config. Yunshu passes the setting to the loaders
it calls, but mlx-vlm and mlx-audio pass ``trust_remote_code=True`` on their own for some families, and transformers
asks on the terminal when nobody passed anything. ``install`` closes both. The question is never asked. While the
setting is off, transformers' own decision is made as if the caller had passed False, so a class it has built in is
used instead of the checkpoint's file; and every import of checkpoint code goes through one function, which refuses.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from yunshu_engine import settings

_FLAG = "_yunshu_remote_code_gate"


class RemoteCodeRefusedError(ValueError):
    def __init__(self, what: str) -> None:
        super().__init__(
            f"{what} needs its own Python code (tokenizer or processor) to load, and Yunshu does not run a "
            "checkpoint's code by default. If you trust this checkpoint, set YUNSHU_TRUST_REMOTE_CODE=1 and "
            "load it again."
        )


def trusted() -> bool:
    return bool(settings.get_bool("YUNSHU_TRUST_REMOTE_CODE"))


def install() -> None:
    from transformers import dynamic_module_utils as dyn

    dyn.TIME_OUT_REMOTE_CODE = 0  # never ask: under launchd nobody answers
    _gate_decision(dyn)
    original = dyn.get_cached_module_file
    if getattr(original, _FLAG, False):
        return

    def get_cached_module_file(path: Any, *args: Any, **kwargs: Any) -> Any:
        if not trusted():
            raise RemoteCodeRefusedError(str(path))
        return original(path, *args, **kwargs)

    setattr(get_cached_module_file, _FLAG, True)
    setattr(dyn, "get_cached_module_file", get_cached_module_file)  # noqa: B010 - replaces a typed upstream function


def _gate_decision(dyn: Any) -> None:
    decide = dyn.resolve_trust_remote_code
    if getattr(decide, _FLAG, False):
        return

    def resolve_trust_remote_code(trust_remote_code: Any, *args: Any, **kwargs: Any):
        return decide(trust_remote_code if trusted() else False, *args, **kwargs)

    setattr(resolve_trust_remote_code, _FLAG, True)
    dyn.resolve_trust_remote_code = resolve_trust_remote_code
    # the auto classes imported it by name; the ones imported later take the new attribute
    for name, module in list(sys.modules.items()):
        if (
            name.startswith("transformers.")
            and getattr(module, "__dict__", {}).get("resolve_trust_remote_code")
            is decide
        ):
            module.__dict__["resolve_trust_remote_code"] = resolve_trust_remote_code


@contextmanager
def explained(what: Any) -> Iterator[None]:
    """Turn transformers' "pass trust_remote_code=True" failures into the setting to change."""
    install()
    try:
        yield
    except RemoteCodeRefusedError:
        raise
    except (ValueError, OSError) as exc:
        if trusted() or "trust_remote_code" not in str(exc):
            raise
        raise RemoteCodeRefusedError(str(what)) from exc
