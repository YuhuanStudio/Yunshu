"""A decode-rate sample must measure the path users get. The engine's min_tokens runs a row un-pipelined ("row not pipelined: processors", 0 pipelined steps), so a sample never sends it: its length comes
from its prompt (a numbered list of 150 items for the long-context streams: Qwen3-Omni-Instruct answered "write a long story" over 32K of notes in 1-3 tokens), the 80% completion rule stays, and the
engine's pipelined-step count of every sample is read from the server log; zero on a model that pipelines plain rows is INFRA."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify import pairedspeed as ps  # noqa: E402


class Client:
    """A model stub: answers with ``tokens`` completion tokens; a request that carries min_tokens would take the slow path (the test reads the bodies)."""

    def __init__(self, tokens=128):
        self.bodies, self.tokens = [], tokens

    def post(self, path, json=None, timeout=None):
        self.bodies.append(json)
        n = min(self.tokens, int(json["max_tokens"]))
        cached = "5" if json["max_tokens"] == 1 else "0"

        class R:
            status_code = 200
            headers = {
                "x-yunshu-ttft-ms": "12.0",
                "x-yunshu-decode-tps": "90.0",
                "x-yunshu-cached-tokens": cached,
            }

            @staticmethod
            def json():
                return {"usage": {"completion_tokens": n, "prompt_tokens": 100}}

        return R()


def sampler(client, log=None, pipelinable=False, decode_tokens=128):
    s = object.__new__(ps.Sampler)
    s.client, s.model, s.decode_tokens = client, "m", decode_tokens
    s.conc, s.warm, s.bodies = {(8192, 0): "notes"}, {}, {}
    s.log_path, s.pipelinable = log, pipelinable
    s.pipe_stats = {
        "samples": 0,
        "pipelined_steps": 0,
        "decode_steps": 0,
        "zero_pipelined": 0,
    }
    return s


def idle(steps, ahead):
    return f"2026-11-30 13:00:39,846 INFO yunshu_engine.round_driver.driver: round driver idle: {steps} decode steps ({ahead} pipelined), 11.3 ms in a step, 0.4 ms between steps\n"


def test_no_decode_sample_sends_min_tokens():
    c = Client()
    s = sampler(c)
    s.sample(ps.Workload("decode", 0, 4, tag="prose"), "nonce")
    s.n_facts = lambda size: 10
    s._conc_sample(ps.Workload(ps.DECODE_CTX_KIND, 8192, 4))
    assert c.bodies and all("min_tokens" not in b for b in c.bodies)


def test_the_long_context_stream_asks_for_a_long_natural_reply_not_the_notes_question():
    c = Client()
    s = object.__new__(ps.Sampler)
    s.client, s.model, s.decode_tokens, s.conc, s.warm, s.notes, s.bodies = (
        c,
        "m",
        128,
        {},
        {},
        {},
        {},
    )
    s.n_facts = lambda size: 5
    w = ps.Workload(ps.DECODE_CTX_KIND, 8192, 4)
    s.conc[(8192, 0)] = "[conc 0] " + ps.facts(5) + ps.CONC_ASK
    assert (
        "numbered list of 150 items" in s.conc[(8192, 0)]
        and "Question:" not in s.conc[(8192, 0)]
    )
    assert s._conc_sample(w)["decode_tps"] == 90.0


def test_a_short_answer_still_voids_the_sample_the_completion_check_stays():
    s = sampler(Client(tokens=3))
    with pytest.raises(
        ps.TooFewTokens, match="too few tokens: the model stopped after 3 tokens"
    ):
        s.sample(ps.Workload("decode", 0, 4, tag="prose"), "nonce")


def test_idle_lines_are_parsed_in_order():
    assert ps.idle_steps(idle(1, 0) + "noise\n" + idle(127, 126)) == [
        (1, 0),
        (127, 126),
    ]


def test_the_pipelined_steps_of_each_sample_are_read_from_the_server_log(tmp_path):
    log = tmp_path / "srv.log"
    # an earlier request's line is never this sample's
    log.write_text("old\n" + idle(500, 0))

    class Logging(Client):
        def post(self, path, json=None, timeout=None):
            with log.open("a") as f:
                f.write(idle(1, 0) + idle(127, 126))
            return super().post(path, json, timeout)

    s = sampler(Logging(), log, pipelinable=True)
    r = s.sample(ps.Workload("decode", 0, 4, tag="prose"), "nonce")
    assert (r["decode_steps"], r["pipelined_steps"]) == (127, 126)
    assert s.pipe_stats == {
        "samples": 1,
        "pipelined_steps": 126,
        "decode_steps": 127,
        "zero_pipelined": 0,
    }


def test_zero_pipelined_steps_on_a_pipelinable_model_is_not_pipelined_infra(tmp_path):
    log = tmp_path / "srv.log"
    log.write_text("")

    plain = "2026-12-01 09:27:19 INFO yunshu_engine.batch_runner: Round driver engaged without drafting (plain row #1)\n"
    drafting = "2026-12-01 09:27:19 INFO yunshu_engine.batch_runner: Round driver engaged with MTP drafting (row #1)\n"

    class Slow(Client):
        engaged = plain

        def post(self, path, json=None, timeout=None):
            with log.open("a") as f:
                f.write(self.engaged + idle(127, 0))
            return super().post(path, json, timeout)

    class Drafting(Slow):
        engaged = drafting

    with pytest.raises(ps.NotPipelined, match="0 pipelined"):
        sampler(Slow(), log).sample(ps.Workload("decode", 0, 4, tag="prose"), "n")
    # the engine's own engagement decides, not the catalog: a drafting row (Flash-Next MTP, the 27B DFlash2) runs rounds, not plain pipelined steps
    r = sampler(Drafting(), log, pipelinable=True).sample(
        ps.Workload("decode", 0, 4, tag="prose"), "n"
    )
    assert r["pipelined_steps"] == 0
    short = sampler(Slow(), log)
    log.write_text("")

    class Short(Client):
        def post(self, path, json=None, timeout=None):
            with log.open("a") as f:
                f.write(plain + idle(3, 0))
            return super().post(path, json, timeout)

    short.client = Short()
    # no steady state to pipeline
    assert (
        short.sample(ps.Workload("decode", 0, 4, tag="prose"), "n")["decode_steps"] == 3
    )


def test_a_not_pipelined_sample_marks_its_cell_infra_not_a_verdict():
    class Arm:
        def enter(self):
            pass

        def sample(self, w, nonce):
            raise ps.NotPipelined("0 pipelined")

    run = ps.Run()
    run.pairs["decode:prose"] = {"base": [], "cand": []}
    live = [ps.Workload("decode", 0, 4, tag="prose")]
    ps.run_chunk({"base": Arm(), "cand": Arm()}, live, run, 0, 1, lambda e: None)
    assert run.infra == {"decode:prose"} and "decode:prose" in run.failed and not live


def test_only_a_model_without_a_drafter_is_pipelinable():
    assert ps.pipelinable({"id": "omni", "traits": ["chat", "vision"]})
    assert not ps.pipelinable({"id": "27b", "traits": ["chat", "mtp_weights"]})
    assert not ps.pipelinable({"id": "x", "traits": ["chat"], "drafter": "mtp"})
    assert not ps.pipelinable(None)


def test_a_log_without_idle_lines_costs_one_wait_not_one_per_sample(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ps, "PIPE_LOG_WAIT_S", 0.3)
    log = tmp_path / "srv.log"
    log.write_text("")
    s = sampler(Client(), log, pipelinable=True)
    for _ in range(3):
        r = s.sample(ps.Workload("decode", 0, 4, tag="prose"), "n")
    assert "pipelined_steps" not in r and s.pipe_blind is True


def test_a_model_that_ends_the_reply_early_is_infra_not_a_missing_metric():
    """W-GENCMP: Qwen3-Omni answers a ~30K prompt in 4-5 tokens on every engine. The cell says so ("too few tokens: model stopped", INFRA) instead of "no comparable speed metrics" FAIL."""

    class Arm:
        def enter(self):
            pass

        def sample(self, w, nonce):
            raise ps.TooFewTokens(
                "decode sample: too few tokens: the model stopped after 4 tokens"
            )

    run = ps.Run()
    run.pairs["decode_ctx@32k"] = {"base": [], "cand": []}
    live = [ps.Workload(ps.DECODE_CTX_KIND, 32768, 4)]
    ps.run_chunk({"base": Arm(), "cand": Arm()}, live, run, 0, 1, lambda e: None)
    assert (
        run.infra == {"decode_ctx@32k"}
        and "too few tokens" in run.failed["decode_ctx@32k"]
    )


def test_the_long_decode_cells_are_not_applicable_for_a_model_that_stops_after_a_long_prompt():
    ws = [
        ps.Workload("decode", 0, 4, tag="prose").__dict__,
        ps.Workload(ps.DECODE_CTX_KIND, 32768, 4).__dict__,
    ]
    kept, na = ps.split_long_decode(ws, ["chat", "stops_after_long_prompt"])
    assert (
        [w["kind"] for w in kept] == ["decode"]
        and list(na) == ["decode_ctx@32k"]
        and "stops_after_long_prompt" in next(iter(na.values()))
    )
    assert ps.split_long_decode(ws, ["chat"]) == (ws, {})
    from yunshu_verify import catalog, spec

    omni = (
        next(e for e in catalog.load() if e["id"] == "qwen3-omni-30b-a3b-instruct-4bit")
        if hasattr(catalog, "load")
        else None
    )
    assert omni is None or "stops_after_long_prompt" in omni["traits"]
    # fv2-omni-ctx-1202: the long follow-up stopped after 16-29 tokens (< 100) behind the same long context: it is N/A for the model too
    for cell_id in ("ab_speed_decode_long", "ab_speed_followup_long"):
        cell = next(c for c in spec.load_cells() if c.id == cell_id)
        assert "!stops_after_long_prompt" in cell.requires, cell_id
