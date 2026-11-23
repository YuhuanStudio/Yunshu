"""A session whose worktree was removed under it must still reach the queue (parity5, 11-23: the wait raised FileNotFoundError and no cell was stored)."""

from pathlib import Path

from yunshu_verify import gpuq


def test_missing_tree_falls_back_to_main_checkout(tmp_path: Path):
    main = tmp_path / "main"
    (main / "scripts/dev").mkdir(parents=True)
    (main / "scripts/dev/gpuq").write_text("")
    assert gpuq.default_gpuq_bin(tmp_path / "gone", main) == str(
        main / "scripts/dev/gpuq"
    )


def test_own_tree_wins(tmp_path: Path):
    own = tmp_path / "own"
    (own / "scripts/dev").mkdir(parents=True)
    (own / "scripts/dev/gpuq").write_text("")
    assert gpuq.default_gpuq_bin(own, tmp_path / "main") == str(
        own / "scripts/dev/gpuq"
    )
