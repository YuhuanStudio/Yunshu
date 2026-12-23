"""Fail-closed CPU gates for the queued multi-arm audit harness."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.research import audit_flag_matrix as audit


def test_models_readiness_request_is_get(monkeypatch):
    seen = []
    response = Mock()
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=None)
    response.read.return_value = b'{"data": []}'

    def opened(req, timeout):
        seen.append(req.get_method())
        return response

    monkeypatch.setattr(audit.urllib.request, "urlopen", opened)
    assert audit.request("http://localhost:18990", "/v1/models", None) == {"data": []}
    assert seen == ["GET"]


def test_a_dry_run_can_never_authorize_a_27b_sweep():
    receipt = {
        "device": "m5",
        "complete": True,
        "smoke": True,
        "dry_run": True,
        "source_sha": "s",
        "areas": ["tools"],
        "arms": [{"rc": 0, "rows": [1]}, {"rc": 0, "rows": [1]}],
    }
    assert not audit.validate_smoke(receipt, "s", ["tools"])
    receipt["dry_run"] = False
    assert audit.validate_smoke(receipt, "s", ["tools"])
    assert not audit.validate_smoke(receipt, "new-source", ["tools"])
    receipt["arms"] = []
    assert not audit.validate_smoke(receipt, "s", ["tools"])


def test_tool_quality_counts_schema_errors_and_drops():
    body = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ]
    }
    good = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {"function": {"name": "read", "arguments": '{"path":"a.py"}'}}
                    ]
                }
            }
        ]
    }
    assert audit.quality(good, body)["malformed"] == 0
    good["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
        '{"path":42}'
    )
    assert audit.quality(good, body)["malformed"] == 1
    dropped = {"choices": [{"message": {"content": "<tool_call>read</tool_call>"}}]}
    assert audit.quality(dropped, body)["dropped"] is True


def test_summary_cannot_hide_missing_pair_or_token_difference():
    trace = {"prompt_digest": "prompt", "digest": "token"}
    rows = [
        {
            "area": "tree",
            "arm": 0,
            "rep": 0,
            "rc": 0,
            "rows": [{"case": "c", "wall_s": 2, "traces": [trace]}],
        }
    ]
    assert audit.summarize(rows)["tree"][0]["eligible"] is False
    rows.append(
        {
            "area": "tree",
            "arm": 1,
            "rep": 0,
            "rc": 0,
            "rows": [
                {"case": "c", "wall_s": 1, "traces": [{**trace, "digest": "changed"}]}
            ],
        }
    )
    summary = audit.summarize(rows)["tree"][0]
    assert summary["wall_speedup"] == 2 and summary["token_parity"] is False


def test_flag_census_covers_all_current_experiments():
    from scripts.research.experimental_flags_plan import plan

    from yunshu_engine import settings

    census = plan()
    assert {row["flag"] for row in census["flags"]} == {
        name
        for name, spec in settings.REGISTRY.items()
        if spec.stability == "experimental"
    }
    assert all(
        row["decide"] and row["evidence"] and row["measurement_argv"]
        for row in census["flags"]
    )


def test_a_failed_tiny_token_parity_cannot_authorize_27b():
    receipt = {
        "device": "m5",
        "complete": True,
        "smoke": True,
        "dry_run": False,
        "source_sha": "s",
        "areas": ["tree"],
        "arms": [{"rc": 0, "rows": [1]}, {"rc": 0, "rows": [1]}],
        "summary": {"tree": [{"token_parity": False}]},
    }
    assert not audit.validate_smoke(receipt, "s", ["tree"])
    receipt["summary"]["tree"][0]["token_parity"] = True
    assert audit.validate_smoke(receipt, "s", ["tree"])


def test_dispatch_requires_real_success_and_submits_only_timing_quiet(tmp_path):
    from scripts.research.audit_flag_dispatch import eligible_smoke, timing_command

    matrix = SimpleNamespace(
        validate_smoke=lambda r, s, a: r.get("valid", False),
        source_sha=lambda: "s",
        AREAS=["tree"],
    )
    assert not eligible_smoke({"state": "pending", "rc": 0}, {"valid": True}, matrix)
    assert not eligible_smoke({"state": "done", "rc": 1}, {"valid": True}, matrix)
    assert not eligible_smoke({"state": "done", "rc": 0}, {"valid": False}, matrix)
    assert eligible_smoke(
        {"state": "done", "rc": 0, "contended": True}, {"valid": True}, matrix
    )
    argv = timing_command(tmp_path / "snapshot", tmp_path / "results", "unique-label")
    assert "--quiet" in argv and argv[argv.index("--priority") + 1] == "-1"
    assert "--require-smoke" in argv and argv[-1].endswith("smoke.json")


def test_tiny_smoke_checkpoint_indexes_its_mtp_head(tmp_path):
    import struct

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "model.safetensors").write_bytes(b"x")
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"language_model.model.a": "model.safetensors"}})
    )
    header = json.dumps({"mtp.fc.weight": {}, "__metadata__": {}}).encode()
    (src / "mtp-weights.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header
    )
    audit.ensure_tiny_mtp(src, dst)
    audit.ensure_tiny_mtp(src, dst)  # idempotent
    weight_map = json.loads((dst / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    assert weight_map["mtp.fc.weight"] == "mtp-weights.safetensors"
    assert "language_model.model.a" in weight_map
    # the source index stays untouched
    assert (
        "mtp.fc.weight"
        not in json.loads((src / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
    )


def test_prompt_digest_accepts_serving_lists_and_array_like_inputs():
    ids = [1, 2, 3]
    assert audit.prompt_digest(ids) == audit.prompt_digest(
        SimpleNamespace(tolist=lambda: ids)
    )


def _hidden_model(root, hidden):
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"hidden_size": hidden}))
    return root


def test_audit_drafter_follows_the_target_not_the_27b(tmp_path, monkeypatch):
    """The audit drafted every target with the 27B DFlash2 drafter; a Flash-Next target (hidden
    2560) must draft with its MTP head (the tfbench default_drafter rule, HARNESS_BUGS 10 / g)."""
    drafter = _hidden_model(tmp_path / "draft", 5120)
    monkeypatch.setattr(audit.tfbench, "D", str(drafter))
    big = _hidden_model(tmp_path / "27b", 5120)
    small = _hidden_model(tmp_path / "fn", 2560)
    (small / "config.json").write_text(
        json.dumps({"hidden_size": 2560, "mtp_num_hidden_layers": 1})
    )
    (small / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc.weight": "m.safetensors"}})
    )
    assert audit.drafter_for(big) == str(drafter)
    assert audit.drafter_for(small) == "mtp"
    assert audit.tree_drafters(small) == ["mtp"]
    assert audit.tree_drafters(big) == ["mtp", str(drafter)]


def test_launcher_trace_wraps_the_async_runner_events(monkeypatch, capsys):
    import asyncio
    import sys
    import types

    from yunshu_engine.arch.qwen35 import dflash_plan
    from yunshu_engine.engine import Engine

    async def events(self, ids, **kw):
        yield "a", 7, "normal", None, 0, None
        yield "", None, "normal", "stop", 0, None

    monkeypatch.setitem(
        sys.modules, "uvicorn", types.SimpleNamespace(run=lambda *a, **k: None)
    )
    monkeypatch.setattr(Engine, "_runner_events", events)
    monkeypatch.setattr(Engine, "_tool_guide", lambda self, *a, **k: None)
    monkeypatch.setattr(dflash_plan, "search_tree", dflash_plan.search_tree)
    audit.launcher(1)

    async def run():
        return [e async for e in Engine._runner_events(None, [1, 2])]

    assert len(asyncio.run(run())) == 2
    out = capsys.readouterr().out
    assert "AUDIT_TRACE" in out and '"complete": true' in out
