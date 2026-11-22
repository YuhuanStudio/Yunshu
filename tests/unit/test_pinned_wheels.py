"""The release's pinned-wheel step: pins, built wheel versions and release requirements agree."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "pinned_wheels", ROOT / "scripts/release/pinned_wheels.py"
)
pw = importlib.util.module_from_spec(_spec)
sys.modules["pinned_wheels"] = pw
_spec.loader.exec_module(pw)

REV = "14dc9c673bce9a51dca4e58f5b2ccae80736431d"
VERSION = "0.32.5.dev20261122+14dc9c67"
PYPROJECT = f"""
[project]
name = "x"
version = "1"
dependencies = [
    "mlx>=0.32.5.dev0",
    "mlx-lm>=0.32.2",
    "Mlx[extra]>=1; sys_platform == 'darwin'",
]
[project.optional-dependencies]
vision = ["mlx-vlm>=0.7.12", "Pillow>=10"]
[tool.uv.sources]
mlx = {{ git = "https://github.com/ml-explore/mlx", rev = "{REV}" }}
"""


def manifest(
    version=VERSION,
    rev=REV,
    names=("mlx-0.32.5.dev20261122+14dc9c67-cp313-cp313-macosx_14_0_arm64.whl",),
):
    return {
        "wheels": {
            "mlx": {
                "rev": rev,
                "version": version,
                "files": [{"name": n, "sha256": "0" * 64} for n in names],
            }
        }
    }


def test_pins_need_full_sha():
    assert pw.load_pins(PYPROJECT) == {
        "mlx": {"git": "https://github.com/ml-explore/mlx", "rev": REV}
    }
    bad = PYPROJECT.replace(REV, REV[:8])
    try:
        pw.load_pins(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("a short rev must be refused")


def test_wheel_parts():
    assert pw.wheel_parts(
        "mlx-0.32.5.dev20261122+14dc9c67-cp313-cp313-macosx_14_0_arm64.whl"
    ) == ("mlx", VERSION, "macosx_14_0_arm64")
    assert pw.wheel_parts("mlx_lm-0.32.2-py3-none-any.whl")[0] == "mlx-lm"


def test_release_pyproject_pins_only_built_names():
    out = pw.release_pyproject(PYPROJECT, {"mlx": VERSION})
    assert f'"mlx=={VERSION}"' in out
    assert f"\"Mlx[extra]=={VERSION}; sys_platform == 'darwin'\"" in out
    assert '"mlx-lm>=0.32.2"' in out and '"mlx-vlm>=0.7.12"' in out
    assert "git =" not in out
    assert pw.requirements_for(out, "mlx") == [
        f"mlx=={VERSION}",
        f"Mlx[extra]=={VERSION}; sys_platform == 'darwin'",
    ]


def test_check_agrees():
    names = {n["name"] for n in manifest()["wheels"]["mlx"]["files"]}
    assert pw.check(PYPROJECT, manifest(), names) == []


def test_check_catches_disagreement():
    n = "mlx-0.32.5.dev20261122+14dc9c67-cp313-cp313-macosx_14_0_arm64.whl"
    assert any("no wheel" in p for p in pw.check(PYPROJECT, {"wheels": {}}, set()))
    assert any(
        "pyproject pins" in p for p in pw.check(PYPROJECT, manifest(rev="a" * 40), {n})
    )
    assert any("missing" in p for p in pw.check(PYPROJECT, manifest(), set()))
    assert any(
        "disagrees" in p
        for p in pw.check(PYPROJECT, manifest(version="0.32.5.dev1+14dc9c67"), {n})
    )
    assert any(
        "prefix" in p
        for p in pw.check(
            PYPROJECT,
            manifest(
                version="0.32.5.dev20261122+deadbeef",
                names=(
                    "mlx-0.32.5.dev20261122+deadbeef-cp313-cp313-macosx_14_0_arm64.whl",
                ),
            ),
            {"mlx-0.32.5.dev20261122+deadbeef-cp313-cp313-macosx_14_0_arm64.whl"},
        )
    )


def test_repo_pins_are_buildable_and_match_the_lock():
    text = (ROOT / "pyproject.toml").read_text()
    pins = pw.load_pins(text)
    assert "mlx" in pins
    lock = (ROOT / "uv.lock").read_text()
    for name, pin in pins.items():
        assert f"?rev={pin['rev']}#{pin['rev']}" in lock, (
            f"uv.lock does not pin {name} at pyproject's rev"
        )
    # With any built version the release metadata drops the git source and pins each requirement.
    out = pw.release_pyproject(
        text, {n: "9.9.9+" + p["rev"][:8] for n, p in pins.items()}
    )
    assert "git = " not in out.split("[tool.uv.sources]")[-1].split("[tool.ruff]")[0]
    for n, p in pins.items():
        reqs = pw.requirements_for(out, n)
        assert reqs and all(f"==9.9.9+{p['rev'][:8]}" in r for r in reqs)


def test_index_lists_every_file_with_hash():
    html = pw.index_html(manifest(), "https://h/")
    assert (
        "https://h/mlx-0.32.5.dev20261122+14dc9c67-cp313-cp313-macosx_14_0_arm64.whl#sha256="
        in html
    )


def test_install_smoke_fails_closed_without_text():
    spec = importlib.util.spec_from_file_location(
        "install_smoke", ROOT / "scripts/release/install_smoke.py"
    )
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    assert sm.completion_text({"choices": [{"message": {"content": "4"}}]}) == "4"
    for bad in (
        {},
        {"choices": []},
        {"choices": [{"message": {"content": "  "}}]},
        {"choices": [{"message": {"content": None}}]},
    ):
        try:
            sm.completion_text(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
