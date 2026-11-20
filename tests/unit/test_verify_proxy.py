"""M9 + M10: the proxy executor (needle logprob, mean accepted length) and its A/B comparison."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors  # noqa: E402
from yunshu_verify.executors import Ctx, Fail, proxy  # noqa: E402
from yunshu_verify.spec import Cell  # noqa: E402

GOLD_IDS = [22, 23, 24, 25]


def _resp(j, status=200):
    return SimpleNamespace(status_code=status, text=str(j), json=lambda: j)


class Client:
    def __init__(self, lp=-0.5, spec=None, ids=GOLD_IDS, rows_ids=None):
        self.lp, self.spec, self.ids, self.rows_ids = lp, spec, ids, rows_ids or ids
        self.paths = []

    def get(self, path, **k):
        return _resp({})

    def post(self, path, json=None, **k):
        self.paths.append(path)
        if path == "/v1/tokenize":
            return _resp({"tokens": self.ids})
        if path == "/v1/completions":
            rows = [
                None,
                *({"token_id": 1, "logprob": -9.0} for _ in range(5)),
                *({"token_id": i, "logprob": self.lp} for i in self.rows_ids),
            ]
            return _resp({"choices": [{"prompt_logprobs": rows}]})
        return _resp(
            {
                "choices": [{"message": {"content": "x"}}],
                "x_yunshu": {"speculative": self.spec},
            }
        )


def _cell(**p):
    return Cell(id="ab_proxy", covers=("x",), level="L2", kind="proxy", params=p)


def _ctx(client, sink=None, log=None):
    return Ctx(
        client=client,
        vars={"model": "m", **({"server_log": str(log)} if log else {})},
        notes={"ab_sink": sink} if sink else {},
    )


def test_needle_logprob_is_the_sum_over_the_gold_tokens_and_goes_to_the_sink():
    got = {}
    out = proxy.run(
        _cell(needle_depths=[0.5], needle_facts=60),
        _ctx(Client(lp=-0.5), lambda cid, d: got.update({cid: d})),
    )
    assert (
        out.evidence["needle_lp"] == {"0.5": -2.0} and got["ab_proxy"] == out.evidence
    )


def test_mean_accepted_length_counts_the_bonus_token_and_is_none_without_drafting():
    spec = {"drafted": 30, "accepted": 20, "rounds": 10}
    out = proxy.run(
        _cell(spec_prompts=[{"name": "a", "text": "hi"}]), _ctx(Client(spec=spec))
    )
    assert out.evidence["mal"] == {"a": 3.0}
    out = proxy.run(
        _cell(spec_prompts=[{"name": "a", "text": "hi"}]), _ctx(Client(spec=None))
    )
    assert out.evidence["mal"] == {"a": None}


def test_gold_tokens_that_do_not_match_the_prompt_tokens_fail_closed():
    with pytest.raises(Fail, match="gold token"):
        proxy.run(
            _cell(needle_depths=[0.5], needle_facts=60),
            _ctx(Client(rows_ids=[1, 2, 3, 4])),
        )


def test_compare_flags_moved_values_one_sided_drafters_and_reports_na_for_no_drafter():
    base = {"needle_lp": {"0.5": -2.0}, "mal": {"a": 3.0, "b": 2.0, "c": None}}
    assert proxy.compare(
        base, {"needle_lp": {"0.5": -2.01}, "mal": {"a": 3.005, "b": 2.0, "c": None}}
    )["ok"]
    r = proxy.compare(
        base, {"needle_lp": {"0.5": -2.5}, "mal": {"a": 3.0, "b": None, "c": None}}
    )
    assert not r["ok"] and len(r["moved"]) == 1 and "needle_lp 0.5" in r["moved"][0]
    assert (
        len(r["one_sided"]) == 1
        and "mal b" in r["one_sided"][0]
        and len(r["na"]) == 1
        and "mal c" in r["na"][0]
    )


def test_validate_refuses_an_empty_or_malformed_proxy_spec():
    executors._load()
    v = executors._VALIDATE["proxy"]
    for bad in (
        {},
        {"needle_depths": [2]},
        {"spec_prompts": [{"name": "a"}]},
        {"needle_depths": [0.5], "needle_facts": 5},
    ):
        with pytest.raises(ValueError):
            v(_cell(**bad))
    v(_cell(needle_depths=[0.5]))


def test_a_pinned_server_runs_python_dash_c_with_the_depth_model_patched_and_a_plain_one_runs_the_module():
    from pathlib import Path

    from yunshu_verify import target

    def server(pin):
        s = object.__new__(target.Server)
        s._argv, s._python, s._models_dir, s.model_dir, s.port, s._env = (
            None,
            "py",
            None,
            Path("/m"),
            1,
            {},
        )
        s._proc_env = {"VERIFY_PIN_DEPTH": "1"} if pin else {}
        return s._command()

    plain, pinned = server(False), server(True)
    assert (
        plain[:3] == ["py", "-m", "yunshu_cli"]
        and pinned[:2] == ["py", "-c"]
        and pinned[3] == "serve"
    )
    code = pinned[2]
    assert (
        "CostCurve.observe = lambda" in code
        and "chain_ms = property" in code
        and "run_module('yunshu_cli'" in code
    )
    compile(code, "<pin>", "exec")


def test_the_proxy_stage_runs_on_pinned_arms_of_its_own_and_arm_spec_pins_them():
    from yunshu_verify import ab

    assert ab.STAGES["proxy"]["arms"] == ("basepin", "candpin")


def test_the_cell_records_whether_the_server_log_shows_the_pin_line(tmp_path):
    from yunshu_verify import target

    code_line = [
        ln for ln in target.PIN_DEPTH_CODE.splitlines() if "draft depth pinned" in ln
    ][0]
    assert (
        proxy.PIN_LINE in code_line
    )  # the line the patch prints is the line the cell looks for
    on, off = tmp_path / "on.log", tmp_path / "off.log"
    on.write_text(proxy.PIN_LINE + "\nserving\n")
    off.write_text("serving\n")
    cell = _cell(needle_depths=[0.5], needle_facts=60)
    assert proxy.run(cell, _ctx(Client(), log=on)).evidence["depth_pinned"] is True
    assert proxy.run(cell, _ctx(Client(), log=off)).evidence["depth_pinned"] is False
    assert (
        proxy.run(cell, _ctx(Client())).evidence["depth_pinned"] is False
    )  # no log: no proof
