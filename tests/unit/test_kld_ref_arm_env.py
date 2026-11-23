"""The kld reference arm is keyed apart from the base arm (PM-KLDREF-INHERIT): KLD_MODE is in its cache-key env, and its cache dir differs."""

from types import SimpleNamespace

import pytest

from yunshu_verify import abkld, refcache


@pytest.fixture
def harness(monkeypatch, tmp_path):
    _, corpus, kstage = abkld._kld_modules()
    monkeypatch.setattr(
        corpus, "load_manifest", lambda *a, **k: {"corpus_sha": "c", "windows": []}
    )
    monkeypatch.setattr(corpus, "load_texts", lambda *a, **k: [])
    monkeypatch.setattr(refcache, "runtime_id", lambda python=None: "rt")
    seen = {}
    real_key = kstage.cache_key

    def spy(name, source_key, ident, env, corpus_sha, mode="prefill", runtime=""):
        seen[name] = {"env": dict(env), "mode": mode}
        return real_key(name, source_key, ident, env, corpus_sha, mode, runtime)

    monkeypatch.setattr(kstage, "cache_key", spy)
    base = SimpleNamespace(key="tree-main", python=None, path=tmp_path)
    cand = SimpleNamespace(key="tree-cand", python=None, path=tmp_path)
    runner = SimpleNamespace(
        model_dir=tmp_path / "absent-model",
        env={"PATH_X": "1"},
        base_env={"BASE_ONLY": "1"},
        cand_env={"CAND_ONLY": "1"},
        base=base,
        cand=cand,
        queue_tree=lambda: tmp_path,
    )
    return runner, seen


@pytest.mark.parametrize("decode", [False, True])
def test_ref_env_carries_kld_mode_base_does_not(harness, decode):
    runner, seen = harness
    abkld.arms_of(runner, decode)
    assert seen["ref"]["env"]["KLD_MODE"] == "ref-fp32-exact-gdn-1"
    assert "KLD_MODE" not in seen["base"]["env"]
    assert "KLD_MODE" not in seen["cand"]["env"]
    assert seen["ref"]["mode"] == ("decode128" if decode else "prefill")


@pytest.mark.parametrize("decode", [False, True])
def test_ref_cache_dir_differs_from_base_on_same_tree(harness, decode):
    runner, _ = harness
    out, _, _, _ = abkld.arms_of(runner, decode)
    assert out["ref"][0].key == out["base"][0].key
    assert out["ref"][2] != out["base"][2]
