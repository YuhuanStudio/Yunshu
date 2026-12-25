"""One real copy of a checkpoint on the helper, and a limit on what our checkout there holds."""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "dev"))
import m3run_guard as g  # noqa: E402


def test_a_checkpoint_of_a_folder_has_one_place_under_either_name():
    assert g.place_of("/m/tiny/gemma4", "gemma4") == ("tiny/gemma4", "gemma4")
    assert g.place_of("/m/tiny/gemma4", "tiny/gemma4") == ("tiny/gemma4", "gemma4")
    assert g.place_of("/m/mlx-community/L", "mlx-community/L") == (
        "mlx-community/L",
        "L",
    )
    assert g.place_of("/m/models/Qwen", "Qwen") == ("Qwen", "")
    assert g.place_of("/m/tiny/x", "ab-spec/x") == ("ab-spec/x", "")


def _run(repo, real, link, incoming=10, limit=1.0):
    script = g.place_script(str(repo), real, link, incoming, limit)
    return subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True)


def test_a_plain_copy_moves_to_its_folder_and_the_name_links_to_it(tmp_path):
    models = tmp_path / ".m3-home/models"
    (models / "gemma4").mkdir(parents=True)
    (models / "gemma4/w").write_text("abc")
    assert _run(tmp_path, "tiny/gemma4", "gemma4").returncode == 0
    assert (models / "gemma4").is_symlink() and not (
        models / "tiny/gemma4"
    ).is_symlink()
    assert (models / "gemma4/w").read_text() == "abc"
    assert (
        _run(tmp_path, "tiny/gemma4", "gemma4").returncode == 0
    )  # a second sync changes nothing
    assert (models / "tiny/gemma4/w").read_text() == "abc"


def test_the_second_copy_goes(tmp_path):
    models = tmp_path / ".m3-home/models"
    for d in ("gemma4", "tiny/gemma4"):
        (models / d).mkdir(parents=True)
        (models / d / "w").write_text("abc")
    assert _run(tmp_path, "tiny/gemma4", "gemma4").returncode == 0
    assert (models / "gemma4").is_symlink()


def test_a_new_checkpoint_past_the_limit_is_refused_and_a_present_one_is_not(tmp_path):
    models = tmp_path / ".m3-home/models"
    (models / "big").mkdir(parents=True)
    (models / "big/w").write_bytes(b"x" * 4 * 1024 * 1024)
    r = _run(tmp_path, "new", "", incoming=1024**2, limit=0.001)
    assert r.returncode == g.LIMIT_EXIT and "big" in r.stderr and "new" in r.stderr
    assert not (models / "new").exists()
    assert _run(tmp_path, "big", "", incoming=1024**2, limit=0.001).returncode == 0
