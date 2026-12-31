"""``settings_contract``: the contract every registered setting keeps, generated from the registry (no per-setting code).

For each setting a cell covers: its ``applies`` class is known; the default and every declared value parse and
round-trip; bad values are rejected with ``SettingError``; a value wins in the order override > environment > config
file > default; and ``docs/CONFIGURATION.md`` is the generated reference. The settings come from the manifest items the
cell covers, so a new setting is checked the day it is registered.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from .. import REPO_ROOT
from ..spec import Cell
from . import Ctx, Fail, Outcome, register

CONFIG_VAR = (
    "YUNSHU_CONFIG",
)  # the environment variable that points at the config file
BAD = {
    "bool": "maybe",
    "int": "1.5x",
    "float": "nan",
    "gb": "-1",
    "json": "{not json",
    "enum": "\x00bad",
}


def _settings():
    from yunshu_engine import settings

    return settings


def _sample(s) -> str:
    """A valid value different from the default, as text."""
    if s.type == "bool":
        return "0" if s.default else "1"
    if s.type == "enum":
        return cast(
            "str",
            next(c for c in s.choices if c != s.default)
            if len(s.choices) > 1
            else s.choices[0],
        )
    if s.type == "int":
        return str(int(s.minimum or 0) + 7)
    if s.type == "float":
        return str((s.minimum or 0) + 1.5)
    if s.type == "gb":
        return "3"
    if s.type == "json":
        return "{}"
    if s.type == "list":
        return "a,b"
    return "/tmp/x" if s.type == "path" else "x"


def _default_text(st, s) -> str | None:
    d = s.default
    if d is None:
        return None
    if s.type == "gb" and not d:
        return "disabled"
    return cast("str | None", st._to_text(d))


def check_setting(st, s, wanted: set[str], home: Path) -> list[str]:
    name, problems = s.name, []

    def attempt(label, fn):
        try:
            return fn()
        except (
            Exception
        ) as exc:  # a contract check failing is the finding, whatever the exception
            problems.append(f"{name}: {label}: {type(exc).__name__}: {exc}")

    if s.applies not in st.APPLIES_CLASSES:
        problems.append(
            f"{name}: applies={s.applies!r} is not one of {st.APPLIES_CLASSES}"
        )
    dt = _default_text(st, s)
    if dt is not None and s.type != "json":
        attempt("default text parses", lambda: st._parse(s, dt))
    if s.type == "bool":
        if "true" in wanted and st._parse(s, "true") is not True:
            problems.append(f"{name}: 'true' does not parse to True")
        if "false" in wanted and st._parse(s, "false") is not False:
            problems.append(f"{name}: 'false' does not parse to False")
    if s.type == "enum":
        for c in s.choices:
            if attempt(f"choice {c!r} parses", lambda c=c: st._parse(s, c)) != (
                c.upper() if s.choices[0].isupper() else c.lower()
            ):
                problems.append(f"{name}: choice {c!r} does not parse to itself")
    if s.minimum is not None and s.type in ("int", "float"):
        attempt("minimum parses", lambda: st._parse(s, f"{s.minimum:g}"))
        try:
            st._parse(s, f"{s.minimum - 1:g}")
            problems.append(
                f"{name}: a value below the minimum {s.minimum:g} is accepted"
            )
        except st.SettingError:
            pass
    if s.type in BAD:
        try:
            st._parse(s, BAD[s.type])
            problems.append(f"{name}: bad {s.type} value {BAD[s.type]!r} is accepted")
        except st.SettingError:
            pass
    if name == "YUNSHU_CONFIG":
        return problems  # the pointer to the config file: its own precedence is the mechanism under test
    sample = _sample(s)
    if (
        name in st.ENV_ONLY
    ):  # the config file and the console refuse it, with the reason
        try:
            st.write_config_values({name: sample}, home / "config.toml")
            problems.append(f"{name}: environment only, but a config file takes it")
        except st.SettingError:
            pass
        return problems
    cfg = home / "config.toml"
    os.environ[CONFIG_VAR[0]] = str(cfg)  # the config layer under test is this file
    st.clear_overrides()
    os.environ.pop(name, None)
    try:
        st.write_config_values({name: sample}, cfg)
        if st.raw(name)[1] != "file":
            problems.append(
                f"{name}: a config-file value is not read (source {st.raw(name)[1]})"
            )
        os.environ[name] = sample
        if st.raw(name)[1] != "env":
            problems.append(f"{name}: the environment does not beat the config file")
        st.set_override(name, sample)
        if st.raw(name)[1] != "cli":
            problems.append(f"{name}: an override does not beat the environment")
    except Exception as exc:
        problems.append(f"{name}: precedence check raised {type(exc).__name__}: {exc}")
    finally:
        os.environ.pop(name, None)
        st.clear_overrides()
        cfg.unlink(missing_ok=True)
    return problems


def docs_in_sync() -> str | None:
    spec: Any = importlib.util.spec_from_file_location(
        "_gen_config_docs", REPO_ROOT / "scripts/gen_config_docs.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = REPO_ROOT / "docs/CONFIGURATION.md"
    if not out.exists() or out.read_text() != mod.pointer():
        return "docs/CONFIGURATION.md is out of date: run scripts/gen_config_docs.py"
    if mod.configuration_pages(check=True):
        return "frontend configuration pages are out of date: run scripts/gen_config_docs.py"
    return None


@contextlib.contextmanager
def isolated_home():
    """A throwaway HOME so config-file writes never touch the real ~/.yunshu; the environment is restored."""
    saved = {k: os.environ.get(k) for k in ("HOME", *CONFIG_VAR)}
    with tempfile.TemporaryDirectory(prefix="verify-settings-") as d:
        os.environ["HOME"] = d
        for k in CONFIG_VAR:
            os.environ.pop(k, None)
        try:
            yield Path(d)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            _settings().clear_overrides()


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    st = _settings()
    wanted: dict[str, set[str]] = {}
    for it in ctx.items(cell):
        name, _, value = it.id.split(":", 1)[1].partition("=")
        wanted.setdefault(name, set()).add(value)
    if not wanted:
        raise Fail("the cell covers no setting")
    problems: list[str] = []
    with isolated_home() as home:
        for name in sorted(wanted):
            problems += check_setting(st, st.REGISTRY[name], wanted[name], home)
    if (d := docs_in_sync()) is not None:
        problems.append(d)
    if problems:
        raise Fail(f"{len(problems)} problems: " + " | ".join(problems[:8]))
    return Outcome(
        metrics=[{"name": "settings_checked", "value": len(wanted), "unit": "count"}]
    )


register("settings_contract", run)
