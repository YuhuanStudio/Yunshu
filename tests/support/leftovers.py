"""What a test leaves behind on an upstream (mlx, mlx-lm, mlx-vlm) module or class, and which test it was.

A patch that outlives its test fails other tests far away (one stand-in failed 34). ``Watch`` compares the loaded upstream
modules and classes before and after every test and remembers, per attribute, the first test that changed it. Two kinds:

- a test's own value (a function or class from a test module, or a Mock): a defect. ``take_fakes`` returns it and puts the
  original back, so one stand-in cannot fail the tests after it.
- anything else (a kernel installed by product code): allowed to stay, since a serving process keeps them too, but listed
  by ``installs`` so an order-dependent failure names its first suspect.
"""

from __future__ import annotations

import sys
import types

UPSTREAM = ("mlx.core", "mlx.nn", "mlx.utils", "mlx_lm", "mlx_vlm")
_MISSING = object()


def watched_name(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in UPSTREAM)


def is_fake(value) -> bool:
    """Defined by a test (or a Mock). Looks through the descriptors a class attribute is wrapped in."""
    if isinstance(value, (staticmethod, classmethod)):
        value = value.__func__
    elif isinstance(value, property):
        value = value.fget
    if type(value).__module__ == "unittest.mock":
        return True
    try:
        owner = getattr(value, "__module__", None)
    except Exception:  # an object with a raising __getattr__ (torch.classes)
        return False
    if not isinstance(owner, str) or not callable(value):
        return False
    return owner == "conftest" or owner.startswith(("test_", "tests."))


PRODUCT = (
    "yunshu_engine.apc_manager",
    "yunshu_engine.batch_runner",
    "yunshu_engine.round_driver.driver",
    "yunshu_engine.round_driver.generic",
)


def is_fake_or_hook(value) -> bool:
    """A test's own value, or a hook of the capture tool: it belongs into a capture server, and left behind on the driver
    it stopped 370 tests after it (2026-12-27)."""
    inner = value.__func__ if isinstance(value, (staticmethod, classmethod)) else value
    owner = getattr(inner, "__module__", None)
    tool = isinstance(owner, str) and owner.removeprefix("scripts.").startswith("kldcap")  # fmt: skip
    return is_fake(value) or (tool and callable(inner))


def _patchable(value) -> bool:
    return callable(value) or isinstance(value, (staticmethod, classmethod, property))


def _ours(value) -> bool:
    if isinstance(value, (staticmethod, classmethod)):
        value = value.__func__
    try:
        owner = getattr(value, "__module__", None)
    except Exception:
        return False
    return callable(value) and isinstance(owner, str) and owner.startswith("yunshu_")


class Watch:
    def __init__(self, names=watched_name, fake=is_fake):
        self._names = names
        self._fake = fake
        self._seen: dict[int, tuple[object, str, dict, tuple]] = {}
        # (id(target), attr) -> (target, label, attr, original, first test)
        self.changed: dict[tuple[int, str], tuple] = {}
        self._fakes: set[tuple[int, str]] = set()

    def _targets(self):
        for name, module in list(sys.modules.items()):
            if not self._names(name) or not isinstance(module, types.ModuleType):
                continue
            yield module, name
            for value in list(vars(module).values()):
                if isinstance(value, type) and value.__module__ == name:
                    yield value, f"{name}.{value.__qualname__}"

    def check(self, test: str | None) -> None:
        """Record what changed since the last call as done by ``test``; None only takes the baseline."""
        for target, label in self._targets():
            namespace = vars(target)
            stamp = tuple(map(id, namespace.values()))
            entry = self._seen.get(id(target))
            if entry is not None and entry[3] == stamp:
                continue
            now = dict(namespace)
            if test is not None:
                if entry is None:
                    # imported during this test, so there is no "before": a test's own value, or one of
                    # Yunshu's (upstream never imports it), is already a patch
                    for attr, value in now.items():
                        if self._fake(value) or _ours(value):
                            self._note(target, label, attr, _MISSING, value, test)
                else:
                    before = entry[2]
                    added = isinstance(target, type)
                    for attr, value in now.items():
                        old = before.get(attr, _MISSING)
                        if old is value or attr.startswith("__"):
                            continue
                        if old is _MISSING and not (added or self._fake(value)):
                            continue  # a submodule or a lazy constant appearing is not a patch
                        if _patchable(value) or _patchable(old):
                            self._note(target, label, attr, old, value, test)
                    for attr, old in before.items():
                        if attr not in now and _patchable(old):
                            self._note(target, label, attr, old, _MISSING, test)
            self._seen[id(target)] = (target, label, now, stamp)

    def _note(self, target, label, attr, old, value, test) -> None:
        key = (id(target), attr)
        first = self.changed.get(key)
        if first is None:
            self.changed[key] = (target, label, attr, old, test)
        elif value is first[3]:  # back to what it was: nothing left behind
            del self.changed[key]
            self._fakes.discard(key)
            return
        if self._fake(value):
            self._fakes.add(key)
        else:
            self._fakes.discard(key)

    def take_fakes(self) -> list[str]:
        """The test values still in place, each put back, as "test left module.Class.attr"."""
        out = []
        for key in sorted(self._fakes, key=lambda k: self.changed[k][1:3]):
            target, label, attr, old, test = self.changed.pop(key)
            current = vars(target).get(attr, _MISSING)
            if current is _MISSING or not self._fake(current):
                continue
            if old is _MISSING:
                delattr(target, attr)
            else:
                setattr(target, attr, old)
            entry = self._seen.get(id(target))
            if entry is not None:
                now = dict(vars(target))
                self._seen[id(target)] = (
                    target,
                    label,
                    now,
                    tuple(map(id, vars(target).values())),
                )
            out.append(f"{test} left its own value on {label}.{attr}")
        self._fakes.clear()
        return out

    def installs(self) -> list[str]:
        """Upstream attributes still replaced by something that is not a test's value, with the test that did it first."""
        return sorted(
            f"{label}.{attr}  first replaced in {test}"
            for key, (_, label, attr, _old, test) in self.changed.items()
            if key not in self._fakes
        )
