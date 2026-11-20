"""The served multi-model script's judge fails closed (CPU)."""

import importlib.util
import pathlib

spec = importlib.util.spec_from_file_location(
    "served_multi_model",
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "served_multi_model.py",
)
smm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smm)


def row(ids, lps=None, finish="stop"):
    return {"ids": ids, "logprobs": lps or [-0.1] * len(ids), "finish": finish}


def test_identical_rows_pass():
    assert smm.judge({"a": [row([1, 2])]}, {"a": [row([1, 2])]})["ok"] is True


def test_a_token_or_logprob_difference_fails():
    assert smm.judge({"a": [row([1, 3])]}, {"a": [row([1, 2])]})["ok"] is False
    assert (
        smm.judge({"a": [row([1, 2], [-0.1, -0.2])]}, {"a": [row([1, 2])]})["ok"]
        is False
    )


def test_missing_family_or_empty_rows_fail_closed():
    assert smm.judge({}, {"a": [row([1])]})["ok"] is False
    assert smm.judge({"a": [row([])]}, {"a": [row([])]})["ok"] is False
    assert (
        smm.judge({"a": [row([1])]}, {"a": [row([1])], "b": [row([1])]})["ok"] is False
    )
