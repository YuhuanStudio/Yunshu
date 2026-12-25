"""The helper's models are a cache: one real copy per checkpoint, kept under a limit by removing the least used."""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts" / "dev"))
import m3run_guard as g  # noqa: E402

MB = 1024**2
LIMIT = 10 * MB / 2**30


def _model(repo, rel, mb=4, age=0):
    d = repo / ".m3-home/models" / rel
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"x" * mb * MB)
    os.utime(d, (time.time() - age, time.time() - age))
    return d


def _place(repo, real, link="", mb=4, job="j"):
    return g.place(str(repo), real, link, mb * MB, LIMIT, job)


def test_a_checkpoint_of_a_folder_has_one_place_under_either_name():
    assert g.place_of("/m/tiny/gemma4", "gemma4") == ("tiny/gemma4", "gemma4")
    assert g.place_of("/m/tiny/gemma4", "tiny/gemma4") == ("tiny/gemma4", "gemma4")
    assert g.place_of("/m/mlx-community/L", "L") == ("mlx-community/L", "L")
    assert g.place_of("/m/models/Qwen", "Qwen") == ("Qwen", "")
    assert g.place_of("/m/tiny/x", "ab-spec/x") == ("ab-spec/x", "")


def test_the_least_recently_used_goes_until_the_new_one_fits(tmp_path):
    old, newer = _model(tmp_path, "old", age=100), _model(tmp_path, "newer", age=10)
    assert _place(tmp_path, "asked") == 0
    assert not old.exists() and newer.exists()
    assert (tmp_path / ".m3-home/models/asked").is_dir()


def test_pinned_tiny_and_kept_checkpoints_stay_and_the_refusal_says_so(
    tmp_path, capsys
):
    kept = [_model(tmp_path, n, mb=3, age=100) for n in ("tiny/a", g.KEEP_MODELS[0])]
    used = _model(tmp_path, "used", age=100)
    assert _place(tmp_path, "used", job="running") == 0  # pins it
    assert _place(tmp_path, "asked", job="other") == g.LIMIT_EXIT
    assert used.exists() and all(d.exists() for d in kept)
    assert "used" in capsys.readouterr().err


def test_a_second_copy_becomes_a_link_and_a_dropped_model_takes_its_link(tmp_path):
    models = tmp_path / ".m3-home/models"
    _model(tmp_path, "L", mb=1), _model(tmp_path, "mlx-community/L", mb=1)
    assert _place(tmp_path, "mlx-community/L", "L", mb=1) == 0
    assert (models / "L").is_symlink() and (models / "L/model.safetensors").exists()
    g.drop(str(tmp_path), ["L"])
    assert (models / "L").exists()  # still pinned by the job that placed it
    (tmp_path / ".m3-home/pins/j").unlink()
    g.drop(str(tmp_path), ["L"])
    assert not (models / "L").is_symlink() and not (models / "mlx-community/L").exists()


def test_a_tokenizer_the_tests_read_stays_and_its_weights_come_back(tmp_path):
    d = _model(tmp_path, g.KEEP_TOKENIZERS[0], mb=8, age=100)
    (d / "tokenizer.json").write_text("{}")
    g.drop(str(tmp_path), [d.name])
    assert (d / "tokenizer.json").exists() and not (d / "model.safetensors").exists()
    used = _model(tmp_path, "used", mb=4, age=50)
    assert (
        _place(tmp_path, d.name, mb=8) == 0
    )  # missing without its weights: room is made
    assert not used.exists() and d.exists()
