"""T0: an arm tree that targets another MLX build than its venv is refused at submit."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import mlxpin  # noqa: E402

MAIN = ("0.32.5.dev20261119+14dc9c673", "14dc9c673")


def tree(tmp_path, rev=None):
    body = '[project]\nname = "x"\n'
    if rev:
        body += f'[tool.uv.sources]\nmlx = {{ git = "https://github.com/ml-explore/mlx", rev = "{rev}" }}\n'
    (tmp_path / "pyproject.toml").write_text(body)
    return tmp_path


def test_tree_without_a_pin_in_an_mlx_main_venv_is_refused(tmp_path):
    msg = mlxpin.mismatch("base", "596a3ffb1564", tree(tmp_path), venv=MAIN)
    assert msg and "base 596a3ffb1" in msg and "predates" in msg and mlxpin.PIN_MERGE in msg and "0.32.5.dev20261119+14dc9c673" in msg


def test_a_matching_pin_passes(tmp_path):
    assert mlxpin.mismatch("base", "c", tree(tmp_path, "14dc9c673bce9a51dca4e58f5b2ccae80736431d"), venv=MAIN) is None


def test_a_different_pin_is_refused(tmp_path):
    msg = mlxpin.mismatch("cand", "c", tree(tmp_path, "aaaaaaaaaaaa"), venv=MAIN)
    assert msg and "pins MLX aaaaaaaaa" in msg


def test_no_pin_and_a_release_venv_passes(tmp_path):
    assert mlxpin.mismatch("base", "c", tree(tmp_path), venv=("0.32.4", None)) is None


def test_venv_without_mlx_is_not_this_checks_business(tmp_path):
    assert mlxpin.mismatch("base", "c", tree(tmp_path), venv=(None, None)) is None


def test_the_real_tree_reads_its_pin_and_this_interpreters_build_is_readable():
    root = Path(__file__).resolve().parents[2]
    assert mlxpin.tree_pin(root) is None or len(mlxpin.tree_pin(root)) >= 7
    assert mlxpin.venv_mlx() is not None
