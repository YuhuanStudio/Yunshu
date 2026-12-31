"""mflux cannot be a published requirement, so a command adds it; the published extra carries the rest."""

import sys
import tomllib
import zipfile
from pathlib import Path

import pytest
import typer

from yunshu_cli import install as cmd
from yunshu_common.extras import MFLUX

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/release"))


def test_the_published_extra_carries_mflux_requirements_and_not_mflux():
    import release_metadata

    text = (ROOT / "pyproject.toml").read_text()
    source = tomllib.loads(text)["project"]["optional-dependencies"]["imagegen"]
    assert MFLUX in source  # a source checkout installs it from the extra
    published = release_metadata.pinned_pyproject(text, (ROOT / "uv.lock").read_text())
    extra = tomllib.loads(published)["project"]["optional-dependencies"]["imagegen"]
    assert not [r for r in extra if r.startswith("mflux")]
    assert extra == [r for r in source if r != MFLUX]


def run(monkeypatch, *, have, missing=(), error=None, uv="/bin/uv"):
    calls, versions = [], {"mflux": have}
    monkeypatch.setattr(cmd, "missing_requirements", lambda: list(missing))
    monkeypatch.setattr(cmd, "_installed", versions.get)
    monkeypatch.setattr(cmd.shutil, "which", lambda name: uv)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    monkeypatch.setattr(cmd, "verify", lambda classes: error)

    def fake(argv, **kw):
        calls.append(argv)
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(cmd.subprocess, "run", fake)
    cmd.install("imagegen")
    return calls


def test_it_adds_mflux_alone_into_this_environment(monkeypatch):
    (argv,) = run(monkeypatch, have=None)
    assert argv[:3] == ["/bin/uv", "pip", "install"] and sys.executable in argv
    assert argv[-2:] == ["--no-deps", MFLUX]
    (argv,) = run(monkeypatch, have="0.23.0", uv=None)
    assert argv[:3] == [sys.executable, "-m", "pip"] and argv[-2:] == [
        "--no-deps",
        MFLUX,
    ]


def test_a_second_run_installs_nothing(monkeypatch):
    assert run(monkeypatch, have=MFLUX.partition("==")[2]) == []


@pytest.mark.parametrize(
    "kw", [{"missing": ["piexif>=1"]}, {"error": "ImportError: no cv2"}]
)
def test_what_is_wrong_is_said_and_fails(monkeypatch, kw):
    with pytest.raises((typer.Exit, SystemExit)):
        run(monkeypatch, have=MFLUX.partition("==")[2], **kw)


def test_only_the_extra_own_requirements_are_asked_for():
    requires = [
        "rich>=1",
        "definitely-absent>=1; extra == 'imagegen'",
        "mflux==0.24.0; extra == 'imagegen'",
        "another-absent; extra == 'audio'",
    ]
    assert cmd.missing_requirements(requires) == ["definitely-absent>=1"]


def test_every_served_picture_model_is_checked():
    classes = cmd.model_classes()
    assert any("Flux2Klein" in c for c in classes) and any(
        "ZImage" in c for c in classes
    )


def test_doctor_says_when_an_upgrade_dropped_mflux():
    from yunshu_gateway.diagnostics.system import check_extras

    have = {"opencv-python": "4.12", "mlx-audio": "1", "llguidance": "1"}
    row = [c for c in check_extras(have.get) if c.name == "pictures"]
    assert row and "yunshu install imagegen" in row[0].fix
    have["mflux"] = MFLUX.partition("==")[2]
    assert not [c for c in check_extras(have.get) if c.name == "pictures"]
    assert not [
        c for c in check_extras({"llguidance": "1"}.get) if c.name == "pictures"
    ]


def test_the_release_checks_every_extra_outside_the_repository(tmp_path):
    import extras_check

    wheel = tmp_path / "yunshu-1-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr(
            "yunshu-1.dist-info/METADATA",
            "Name: yunshu\nProvides-Extra: audio\nProvides-Extra: imagegen\n",
        )
    assert extras_check.extras(wheel) == ["audio", "imagegen"]
    venv, install, _version, add = extras_check.steps(
        wheel, "imagegen", tmp_path, "3.14"
    )
    assert "--no-config" in venv and "--no-config" in install
    assert add[-2:] == ["install", "imagegen"]
    workflow = (ROOT / ".github/workflows/release.yml").read_text()
    assert "scripts/release/extras_check.py" in workflow
