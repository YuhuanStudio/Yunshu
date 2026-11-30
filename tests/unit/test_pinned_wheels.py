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
    out = pw.release_pyproject(PYPROJECT, {"mlx": [(VERSION, None)]})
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
        text, {n: [("9.9.9+" + p["rev"][:8], None)] for n, p in pins.items()}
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


NAX = VERSION + ".nax"


def nax_manifest():
    m = manifest()
    m["wheels"]["mlx"]["nax"] = {"version": NAX, "darwin_min": pw.NAX_DARWIN_MIN}
    m["wheels"]["mlx"]["files"].append(
        {"name": f"mlx-{NAX}-cp313-cp313-macosx_26_0_arm64.whl", "sha256": "0" * 64}
    )
    return m


def _marker_env(release):
    from packaging.markers import Marker

    def pick(reqs):
        from packaging.requirements import Requirement

        return [
            str(r.specifier)
            for r in map(Requirement, reqs)
            if r.marker is None
            or r.marker.evaluate(
                {"platform_release": release, "sys_platform": "darwin"}
            )
        ]

    assert Marker  # imported for the failure message above
    return pick


def test_nax_wheel_is_selected_only_where_macos_runs_it():
    names = {f["name"] for f in nax_manifest()["wheels"]["mlx"]["files"]}
    assert pw.check(PYPROJECT, nax_manifest(), names) == []
    out = pw.release_pyproject(PYPROJECT, pw.manifest_pins(nax_manifest()))
    reqs = pw.requirements_for(out, "mlx")
    pick = _marker_env
    for release, want in (
        (
            "25.1.0",
            f"=={VERSION}",
        ),  # macOS 26.1: generic wheel (the NAX binaries carry minos 26.2)
        ("25.0.0", f"=={VERSION}"),
        ("24.6.0", f"=={VERSION}"),  # macOS 15
        ("25.2.0", f"=={NAX}"),  # macOS 26.2
        ("27.2.0", f"=={NAX}"),
    ):
        got = [r for r in reqs if "Mlx[" not in r]
        assert [x for x in pick(release)(got)] == [want], release


def test_tag_choice_pip_cannot_express_macosx_26_2():
    from packaging.tags import mac_platforms

    for host in ((27, 2), (26, 2), (26, 1)):
        tags = set(mac_platforms(host, "arm64"))
        assert not any("_26_2_" in t or t.endswith("_26_2") for t in tags)
        assert "macosx_26_0_arm64" in tags or host < (26, 0)
    # so the tag stays macosx_26_0 and the version + marker keep 26.0/26.1 on the generic wheel
    assert pw.MLX_VARIANTS[-1][1] == "macosx_26_0_arm64"
    assert pw.NAX_DARWIN_MIN == "25.2"


def test_tested_pins_come_from_the_lock_for_every_patched_package():
    import json

    vendor = json.loads((ROOT / "vendor.json").read_text())
    lock = (ROOT / "uv.lock").read_text()
    built = set(pw.load_pins((ROOT / "pyproject.toml").read_text()))
    pins = pw.tested_pins(vendor, lock, built)
    patched = {pw.norm(e["package"]) for e in vendor["patches"]}
    assert set(pins) == patched - built
    assert {"mlx-vlm", "mlx-audio", "mlx-lm"} <= set(pins)
    versions = pw.lock_versions(lock)
    for name, [(version, marker)] in pins.items():
        assert version == versions[name] and marker is None
    out = pw.release_pyproject((ROOT / "pyproject.toml").read_text(), pins, set())
    for name, [(version, _)] in pins.items():
        reqs = pw.requirements_for(out, name)
        assert reqs and all(f"=={version}" in r for r in reqs), name


def test_pin_transitive_adds_mlx_audio_beside_mlx_vlm_in_extras():
    import tomllib

    pins = {"mlx-vlm": [("0.7.12", None)], "mlx-audio": [("0.6.5", None)]}
    text = (ROOT / "pyproject.toml").read_text()
    out = pw.pin_transitive(
        pw.release_pyproject(text, pins, set()), "mlx-vlm", pins, ["mlx-audio"]
    )
    project = tomllib.loads(out)["project"]
    extras = project["optional-dependencies"]
    # mlx-vlm is a core dependency (every checkpoint loads through it) and the omni extra repeats it
    for requirements in (project["dependencies"], extras["omni"]):
        assert (
            "mlx-audio==0.6.5" in requirements and "mlx-vlm==0.7.12" in requirements
        )
    assert extras["audio"].count("mlx-audio==0.6.5") == 1
    # idempotent
    assert pw.pin_transitive(out, "mlx-vlm", pins, ["mlx-audio"]) == out
