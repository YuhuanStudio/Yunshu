"""embedding pooling auto-detection was dead for HF-repo-id models.

_resolve_embedding_pooling() looked for sentence-transformers' 1_Pooling/config.json by joining
it onto the RAW model_name. For the common HF-repo-id deployment (e.g. "BAAI/bge-base-en-v1.5")
that produced "BAAI/bge-base-en-v1.5/1_Pooling/config.json" — a relative path that never exists
on disk → isfile False → every repo-id-served model fell through to MEAN. CLS-trained BGE models
were silently MEAN-pooled (wrong embedding space, degraded retrieval) — the exact bug wrote
the function to fix, defeated for anything but an explicit local dir. Fix: resolve the repo id to
its local snapshot (hf_repo_to_path) before the join, mirroring the engine's own load path.
"""

from __future__ import annotations

import json
import os
import tempfile

from yunshu_engine.text_embedder import TextEmbedder


def _engine_with_model(model_name):
    eng = TextEmbedder.__new__(TextEmbedder)
    eng.model_name = model_name
    eng._embed_pooling = None
    return eng


def _pooling_dir(flag: str) -> str:
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "1_Pooling"))
    with open(os.path.join(d, "1_Pooling", "config.json"), "w") as f:
        json.dump({flag: True}, f)
    return d


def test_cls_and_last_detected_from_local_dir():
    assert (
        _engine_with_model(
            _pooling_dir("pooling_mode_cls_token")
        )._resolve_embedding_pooling()
        == "CLS"
    )
    assert (
        _engine_with_model(
            _pooling_dir("pooling_mode_lasttoken")
        )._resolve_embedding_pooling()
        == "LAST"
    )


def test_unknown_repo_id_falls_back_to_mean_no_crash():
    assert (
        _engine_with_model("NonExistent/repo-xyz-999")._resolve_embedding_pooling()
        == "MEAN"
    )


def test_plain_model_dir_without_pooling_config_is_mean():
    d = tempfile.mkdtemp()  # no 1_Pooling
    assert _engine_with_model(d)._resolve_embedding_pooling() == "MEAN"


def test_repo_id_resolves_to_its_local_snapshot_before_the_pooling_lookup(monkeypatch):
    """A repo id (not a directory) is resolved with hf_repo_to_path and the CLS flag is read from THAT snapshot: before the fix every
    repo-id-served CLS model came back MEAN."""
    from yunshu_engine import checkpoint_kind

    snapshot = _pooling_dir("pooling_mode_cls_token")
    asked = []
    monkeypatch.setattr(
        checkpoint_kind, "hf_repo_to_path", lambda repo: asked.append(repo) or snapshot
    )
    assert (
        _engine_with_model("BAAI/bge-base-en-v1.5")._resolve_embedding_pooling()
        == "CLS"
    )
    assert asked == ["BAAI/bge-base-en-v1.5"]
    asked.clear()
    # a real directory is used as is
    assert _engine_with_model(snapshot)._resolve_embedding_pooling() == "CLS"
    assert asked == []
