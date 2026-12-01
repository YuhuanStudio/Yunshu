"""The verify server must see the drafter candidates a user's server would (T2 used to serve MTP only)."""

from pathlib import Path

from yunshu_engine import spec_select
from yunshu_verify.target import Server


def _lib(tmp_path: Path) -> tuple[Path, Path]:
    model = tmp_path / "lib" / "Qwen-Model"
    drafter = tmp_path / "lib" / "Qwen-Model-DFlash2"
    for d in (model, drafter):
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
    return model, drafter


def _server_env(tmp_path: Path, model: Path, env: dict, monkeypatch) -> dict:
    cap: dict = {}
    monkeypatch.setattr(Server, "_launch", lambda self: cap.update(env=self._env))
    monkeypatch.setattr("yunshu_verify.target.assert_one_tree", lambda *a, **k: None)
    Server(model, env, tmp_path / "s.log")
    return cap["env"]


def test_server_sees_the_library_drafter(tmp_path, monkeypatch):
    model, drafter = _lib(tmp_path)
    env = _server_env(tmp_path, model, {}, monkeypatch)
    assert env["YUNSHU_MODELS_DIR"] == str(model.parent)
    monkeypatch.setenv("YUNSHU_MODELS_DIR", env["YUNSHU_MODELS_DIR"])
    assert drafter in spec_select._candidate_dirs(spec_select.search_roots(None))


def test_explicit_settings_win(tmp_path, monkeypatch):
    model, _ = _lib(tmp_path)
    env = _server_env(
        tmp_path,
        model,
        {"YUNSHU_MODELS_DIR": "/x", "YUNSHU_DRAFT": "mtp"},
        monkeypatch,
    )
    assert env["YUNSHU_MODELS_DIR"] == "/x"
    assert env["YUNSHU_DRAFT"] == "mtp"


def test_org_layout_resolves_to_the_library_root(tmp_path, monkeypatch):
    from yunshu_verify import session
    from yunshu_verify.target import library_root

    lib = tmp_path / "lib"
    model = lib / "Org" / "Model"
    model.mkdir(parents=True)
    monkeypatch.setattr(session, "DEFAULT_MODEL_DIRS", (str(lib),))
    assert library_root(model) == lib.resolve()
