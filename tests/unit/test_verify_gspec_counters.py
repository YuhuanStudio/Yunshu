"""Speculation counters of the gspec cells: read from the response (x_yunshu), summed per prompt, and gated (no server, no GPU).

A response without the counters is a failure, never a pass: the gate fails closed. The fakes below stand in for the HTTP client
(`post` returns a response, `stream` yields the SSE lines the gateway writes; the x_yunshu object rides on the usage chunk).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import ab  # noqa: E402
from yunshu_verify.executors import Ctx, golden, speed  # noqa: E402
from yunshu_verify.executors import _wire as w  # noqa: E402

XY = {
    "request_id": "r",
    "speculative": {
        "mode": "ngram",
        "drafted": 12,
        "accepted": 8,
        "acceptance_rate": 0.667,
    },
}
USAGE = {"prompt_tokens": 5, "completion_tokens": 2}


class Resp:
    def __init__(self, status=200, body=None, lines=()):
        self.status_code, self._body, self._lines = status, body, list(lines)

    def json(self):
        return self._body

    def iter_lines(self):
        return iter(self._lines)

    def read(self):
        return b""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Client:
    def __init__(self, post=None, lines=()):
        self._post, self._lines = post, list(lines)

    def post(self, path, json=None):
        return self._post

    def stream(self, method, path, json=None):
        return Resp(lines=self._lines)


def sse(*events):
    return [f"data: {json.dumps(e)}" for e in events] + ["data: [DONE]"]


def token(t):
    return {
        "choices": [
            {
                "delta": {"content": t},
                "logprobs": {"content": [{"token": t, "logprob": -0.1}]},
            }
        ]
    }


def usage_chunk(x=None):
    return {"choices": [], "usage": USAGE, **({"x_yunshu": x} if x is not None else {})}


# -- the wire: one response's counters ---------------------------------------------------------------------------------------


def test_counts_read_drafted_and_accepted_and_treat_the_engines_none_as_zero():
    c = w.spec_counts(XY)
    assert (c["drafted"], c["accepted"], c["mode"], c["responses"], c["missing"]) == (
        12,
        8,
        "ngram",
        1,
        0,
    )
    zero = w.spec_counts(
        {"speculative": {"mode": "ngram", "drafted": None, "accepted": None}}
    )
    assert (zero["drafted"], zero["accepted"], zero["missing"]) == (0, 0, 0)


def test_spec_off_response_is_a_real_zero_and_no_object_is_missing():
    off = w.spec_counts({"speculative": None})
    assert (off["drafted"], off["mode"], off["missing"]) == (0, None, 0)
    assert w.spec_counts(None)["missing"] == 1
    assert w.spec_counts({"usage": {}})["missing"] == 1


def test_spec_sum_adds_counts_and_keeps_missing():
    s = w.spec_sum(w.spec_counts(XY), w.spec_counts(XY), w.spec_counts(None))
    assert (s["responses"], s["drafted"], s["accepted"], s["missing"]) == (3, 24, 16, 1)
    assert w.spec_sum()["responses"] == 0


def test_chat_non_stream_carries_the_counters_on_the_body():
    g = w.chat(
        Ctx(
            client=Client(
                post=Resp(
                    body={
                        "choices": [{"message": {"content": "x"}}],
                        "usage": USAGE,
                        "x_yunshu": XY,
                    }
                )
            ),
            vars={"model": "m"},
        ),
        {"messages": []},
    )
    assert g.spec["drafted"] == 12 and g.spec["missing"] == 0


def test_chat_non_stream_without_x_yunshu_is_missing():
    body = {"choices": [{"message": {"content": "x"}}], "usage": USAGE}
    g = w.chat(
        Ctx(client=Client(post=Resp(body=body)), vars={"model": "m"}), {"messages": []}
    )
    assert g.spec["missing"] == 1


def test_chat_stream_reads_the_counters_from_the_usage_chunk():
    lines = sse(token("a"), usage_chunk(XY))
    g = w.chat(
        Ctx(client=Client(lines=lines), vars={"model": "m"}),
        {"messages": []},
        stream=True,
    )
    assert g.spec["accepted"] == 8 and g.spec["missing"] == 0
    g2 = w.chat(
        Ctx(client=Client(lines=sse(token("a"), usage_chunk())), vars={"model": "m"}),
        {"messages": []},
        stream=True,
    )
    assert g2.spec["missing"] == 1


def test_timed_stream_reports_the_counters_of_its_own_response():
    r = w.timed_stream(
        Client(lines=sse(token("a"), token("b"), usage_chunk(XY))), "m", "p", 8
    )
    assert len(r["tokens"]) == 2 and r["spec"]["drafted"] == 12
    assert (
        w.timed_stream(Client(lines=sse(token("a"), usage_chunk())), "m", "p", 8)[
            "spec"
        ]["missing"]
        == 1
    )


# -- the executors: per-prompt sums into the cell's evidence -----------------------------------------------------------------


def test_decode_cell_sums_each_prompt_over_its_measured_responses(monkeypatch):
    calls = []

    def fake(client, model, prompt, max_tokens=48, min_tokens=None):
        calls.append(prompt)
        return {
            "ttft_s": 0.1,
            "decode_tps": 50.0,
            "tokens": ["t"] * 40,
            "cached": 0,
            "prompt_tokens": 9,
            "spec": w.spec_counts(XY),
        }

    monkeypatch.setattr(w, "timed_stream", fake)
    cell = SimpleNamespace(
        params={
            "prompts": [{"name": "copy_code", "text": "copy me"}],
            "reps": 2,
            "min_tokens": 30,
            "max_tokens": 64,
        },
        timing=True,
    )
    out = speed._decode(cell, Ctx(client=None, vars={"model": "m"}))
    assert len(calls) == 3  # one discarded warm-up, two measured repeats
    got = out.evidence["spec"]["copy_code"]
    assert (got["responses"], got["drafted"], got["accepted"], got["missing"]) == (
        2,
        24,
        16,
        0,
    )


def test_digest_concurrent_capture_adds_the_solo_and_concurrent_counters(monkeypatch):
    prompts = [{"name": "copy_code", "text": "q"}, {"name": "facts", "facts": 10}]
    cell = SimpleNamespace(
        params={
            "mode": "digest",
            "concurrent": True,
            "prompt": prompts,
            "max_tokens": 4,
        }
    )

    def one(ctx, it, p, extra):
        return {
            "digest": it["name"],
            "n": 1,
            "prompt_tokens": 1,
            "tokens": ["t"],
            "logprobs": [0.0],
            "spec": w.spec_counts(XY),
        }

    monkeypatch.setattr(golden, "_digest_one", one)
    monkeypatch.setattr(golden.w, "thinking_off", lambda c: {})
    monkeypatch.setattr(golden.w, "card", lambda ctx: None)
    out = golden._capture(cell, "ok")
    assert (
        out["copy_code"]["spec"]["drafted"] == 24
        and out["copy_code"]["spec"]["responses"] == 2
    )


# -- the gate ----------------------------------------------------------------------------------------------------------------


def counts(drafted=12, accepted=8, missing=0, responses=1):
    return {
        **w.spec_counts(XY),
        "drafted": drafted,
        "accepted": accepted,
        "missing": missing,
        "responses": responses,
    }


def test_gate_passes_when_every_copy_prompt_drafted_and_accepted():
    fail, nums = ab.spec_gate(
        {"copy_code": counts(), "facts": counts(0, 0)},
        spec_on=True,
        expect=["copy_code", "facts"],
    )
    assert fail == []
    assert nums["copy_code"] == {"drafted": 12, "accepted": 8, "accept_rate": 0.667}
    assert (
        nums["facts"]["accept_rate"] is None
    )  # a non-copy prompt is reported, never gated


@pytest.mark.parametrize("drafted, accepted", [(0, 0), (5, 0)])
def test_gate_fails_a_spec_on_copy_prompt_that_never_drafted_or_accepted(
    drafted, accepted
):
    fail, _ = ab.spec_gate(
        {"copy_code": counts(drafted, accepted)}, spec_on=True, expect=["copy_code"]
    )
    assert fail == [
        f"copy_code: drafter engaged by label but never drafted/accepted (drafted {drafted}, accepted {accepted})"
    ]


def test_gate_spec_off_arm_must_draft_nothing():
    assert (
        ab.spec_gate({"copy_code": counts(0, 0)}, spec_on=False, expect=["copy_code"])[
            0
        ]
        == []
    )
    fail, _ = ab.spec_gate(
        {"copy_code": counts(3, 2)}, spec_on=False, expect=["copy_code"]
    )
    assert fail == ["copy_code: spec-off arm drafted 3 tokens (must be 0)"]


@pytest.mark.parametrize(
    "bad", [None, counts(missing=1, responses=0), counts(missing=1)]
)
def test_gate_fails_closed_when_counters_are_missing(bad):
    for on in (True, False):
        fail, _ = ab.spec_gate({"copy_code": bad}, spec_on=on, expect=["copy_code"])
        assert fail == [
            "copy_code: no speculation counters in the response (x_yunshu.speculative), so speculation cannot be shown"
        ]
    fail, _ = ab.spec_gate(
        {}, spec_on=True, expect=["copy_code"]
    )  # a prompt that never reported is missing too
    assert "no speculation counters" in fail[0]


def test_gate_needs_a_copy_prompt_to_show_speculation_on():
    fail, _ = ab.spec_gate({"facts": counts()}, spec_on=True, expect=["facts"])
    assert fail == ["no copy_* prompt to show speculation on"]


def test_prompt_names_and_the_shipped_gspec_cells_name_copy_prompts():
    import tomllib

    cells = tomllib.loads(
        (
            Path(__file__).resolve().parents[2] / "python/yunshu_verify/specs/ab.toml"
        ).read_text()
    )["cell"]
    for cid in ("ab_gspec_identity", "ab_gspec_concurrent_identity"):
        assert any(n.startswith(ab.COPY_PREFIX) for n in ab.prompt_names(cells[cid]))
    # prose_free repeats nothing: the cost of a window that never lands shows there (not gated for drafting)
    assert ab.prompt_names(cells["ab_gspec_speed_decode"]) == [
        "copy_code",
        "copy_prose",
        "prose_free",
    ]


def test_spec_line_for_the_verdict():
    line = ab.spec_en(
        {
            "cand": {
                "c": {"copy_code": {"drafted": 3, "accepted": 2, "accept_rate": 0.667}}
            }
        }
    )
    assert line == "cand c/copy_code drafted 3 accepted 2 (rate 0.667)"


def test_a_tiny_tier_with_a_random_head_reports_not_applicable_instead_of_failing():
    """11-24: ab identity on tiny-flashnext failed even main-vs-main (the tiny MTP head is random, accepted 0: spec on == spec off compared plain
    rows). On the tiny tier the acceptance check is not applicable, with the reason in the numbers; real models still fail closed, and the
    off-arm check (nothing drafted) and the counters-present check stay."""
    zero = counts(12, 0)
    fail, _ = ab.spec_gate({"copy_code": zero}, spec_on=True, expect=["copy_code"])
    assert fail and "never drafted/accepted" in fail[0]
    fail, nums = ab.spec_gate(
        {"copy_code": zero}, spec_on=True, expect=["copy_code"], tiny=True
    )
    assert (
        fail == [] and nums["copy_code"]["not_applicable"] == ab.tiny_no_accept_reason
    )
    # a cell over its items (identity)
    items = {"a": zero, "b": counts(0, 0)}
    assert ab.spec_cell_gate(items, spec_on=True)[0]
    f, n = ab.spec_cell_gate(items, spec_on=True, tiny=True)
    assert (
        f == []
        and n["not_applicable"] == ab.tiny_no_accept_reason
        and n["accepted"] == 0
    )
    # fail-closed parts stay on the tiny tier: a spec-off arm that drafted, and a response without counters
    assert ab.spec_cell_gate({"a": counts(5, 0)}, spec_on=False, tiny=True)[0]
    assert ab.spec_cell_gate({"a": None}, spec_on=True, tiny=True)[0]
    # a tiny arm that DID accept is reported normally
    assert (
        "not_applicable"
        not in ab.spec_cell_gate({"a": counts(12, 8)}, spec_on=True, tiny=True)[1]
    )


def test_a_model_whose_drafter_does_not_draft_is_not_applicable_not_a_fail():
    """qwen3.5-2b (no MTP head, no drafter on disk): 'drafter engaged by label but never drafted' failed ab identity. The catalog trait no_draft
    makes it not applicable, with the reason in the numbers; the spec-off arm and the missing-counters checks stay fail-closed."""
    from yunshu_verify import session

    zero = counts(0, 0)
    assert ab.spec_cell_gate({"a": zero}, spec_on=True)[0]  # no trait: still a failure
    f, n = ab.spec_cell_gate({"a": zero}, spec_on=True, na_reason=ab.no_draft_reason)
    assert (
        f == []
        and n["not_applicable"] == ab.no_draft_reason
        and "trait no_draft" in n["not_applicable"]
    )
    fail, nums = ab.spec_gate(
        {"copy_code": zero},
        spec_on=True,
        expect=["copy_code"],
        na_reason=ab.no_draft_reason,
    )
    assert fail == [] and nums["copy_code"]["not_applicable"] == ab.no_draft_reason
    assert ab.spec_cell_gate(
        {"a": counts(5, 0)}, spec_on=False, na_reason=ab.no_draft_reason
    )[0]
    assert ab.spec_cell_gate({"a": None}, spec_on=True, na_reason=ab.no_draft_reason)[0]
    assert "no_draft" in session.catalog_entry("qwen3.5-2b-mlx-bf16")["traits"]
    assert "mtp_head" not in session.catalog_entry("qwen3.5-2b-mlx-bf16")["traits"]


def test_no_draft_trait_needs_evidence_on_disk(tmp_path, monkeypatch):
    """review 7: the static trait must not mask a drafter that appears (head tensors or a matching DFlash drafter) and then stops drafting."""
    from types import SimpleNamespace

    from yunshu_engine import mtp_checkpoint, spec_select
    from yunshu_verify.abstages_identity import IdentityStages

    (tmp_path / "config.json").write_text(
        '{"num_hidden_layers": 24, "hidden_size": 2048}'
    )
    host = IdentityStages.__new__(IdentityStages)
    host.entry = {"traits": ["chat", "no_draft"]}
    host.model_dir = tmp_path
    host.a = SimpleNamespace(models_dir=None)
    monkeypatch.setattr(mtp_checkpoint, "ships_mtp_tensors", lambda p: False)
    monkeypatch.setattr(spec_select, "find_dflash_drafter", lambda cfg, d=None: None)
    # no head, no drafter: proven not applicable
    assert host.no_draft_reason() == ab.no_draft_reason
    monkeypatch.setattr(
        spec_select, "find_dflash_drafter", lambda cfg, d=None: "/m/Qwen3.5-2B-DFlash"
    )
    # a drafter appeared: never-drafted is a FAIL again
    assert host.no_draft_reason() is None
    monkeypatch.setattr(spec_select, "find_dflash_drafter", lambda cfg, d=None: None)
    monkeypatch.setattr(mtp_checkpoint, "ships_mtp_tensors", lambda p: True)
    assert host.no_draft_reason() is None
    host.entry = {"traits": ["chat"]}
    assert host.no_draft_reason() is None
    host.entry = {"traits": ["no_draft"]}
    host.model_dir = tmp_path / "missing"  # evidence unreadable: fail closed
    monkeypatch.setattr(mtp_checkpoint, "ships_mtp_tensors", lambda p: False)
    assert host.no_draft_reason() is None
