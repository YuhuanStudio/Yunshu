"""``yunshu config set`` never shows a secret (B-089)."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from yunshu_cli import app


@pytest.mark.parametrize("flags", [[], ["--json"]])
def test_a_secret_is_saved_privately_and_not_shown(tmp_path, flags):
    path = tmp_path / "c.toml"
    r = CliRunner().invoke(
        app, [*flags, "config", "set", "auth_token", "sk-VERY-SECRET", "-c", str(path)]
    )
    assert r.exit_code == 0, r.output
    assert "sk-VERY-SECRET" not in r.output and "***" in r.output
    assert "sk-VERY-SECRET" in path.read_text()
    assert path.stat().st_mode & 0o077 == 0
