"""bigmoe_compare_arms.py fails closed: a hash difference, a spec != plain pair or a request error is never a pass."""

import importlib.util
import json
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "bigmoe_compare_arms",
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "bigmoe_compare_arms.py",
)
cmp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cmp)


def _req(mode, sha, **kw):
    return dict(mode=mode, text_sha=sha, decode_tok_s=10.0, ttft_s=1.0, **kw)


def _arm(sha_plain="a", sha_spec="a", extra=()):
    return dict(
        requests=[
            _req("ladder_plain", sha_plain, rung=1024),
            _req("ladder_spec", sha_spec, rung=1024),
            *extra,
        ],
        attach=None,
        peak=None,
    )


def _run(tmp_path, monkeypatch, arms, ref=None):
    p = tmp_path / "n.json"
    p.write_text(json.dumps(dict(arms=arms)))
    argv = ["x", str(p)]
    if ref is not None:
        (tmp_path / "r.json").write_text(json.dumps(dict(arms=dict(streamed65=ref))))
        argv += ["--ref", str(tmp_path / "r.json")]
    monkeypatch.setattr(sys, "argv", argv)
    return cmp.main()


def test_identical_arms_and_reference_pass(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, dict(a=_arm(), b=_arm()), ref=_arm()) == 0


def test_a_different_hash_in_another_arm_fails(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, dict(a=_arm(), b=_arm("z", "z"))) == 1


def test_a_different_hash_against_the_reference_fails(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, dict(a=_arm()), ref=_arm("q", "q")) == 1


def test_spec_not_equal_to_plain_fails(tmp_path, monkeypatch):
    assert _run(tmp_path, monkeypatch, dict(a=_arm("a", "b"))) == 1


def test_a_request_error_or_an_arm_error_fails(tmp_path, monkeypatch):
    assert (
        _run(
            tmp_path,
            monkeypatch,
            dict(a=_arm(extra=[dict(mode="plain", session=0, error="boom")])),
        )
        == 1
    )
    assert _run(tmp_path, monkeypatch, dict(a=dict(error="load failed"))) == 1
