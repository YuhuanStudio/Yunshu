import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "docs"))

import console_shots_content as shots  # noqa: E402


def test_demo_project_is_a_small_git_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(shots, "DEMO_ROOT", tmp_path / "root")
    monkeypatch.setattr(shots, "PROJECT", tmp_path / "root" / "todo-cli")
    shots.make_project()
    assert sorted(p.name for p in shots.PROJECT.iterdir()) == [
        ".git",
        "README.md",
        "test_todo.py",
        "todo.py",
    ]
    compile((shots.PROJECT / "todo.py").read_text(), "todo.py", "exec")


def test_shots_cover_every_language():
    assert set(shots.console_shots.LANGS) == {"en", "zh-CN", "zh-TW"}
