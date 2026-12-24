"""CPU: the memory probe is remembered per checkpoint and limits, and a load beside running replies measures when idle."""

import asyncio
from types import SimpleNamespace

import pytest

from yunshu_engine import probe_memo
from yunshu_engine.engine import Engine
from yunshu_engine.kernels import gpu_probe
from yunshu_engine.memory_admission import PREFILL_STEP, unmeasured_workspace

CONFIG = {
    "model_type": "qwen3_5",
    "hidden_size": 2816,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "num_hidden_layers": 4,
}


@pytest.fixture(autouse=True)
def certs(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_probe, "_cert_file", lambda: tmp_path / "certs.json")
    monkeypatch.setattr(
        gpu_probe, "caps", lambda: SimpleNamespace(fingerprint=lambda: "g17")
    )


def test_a_stored_result_is_found_under_the_same_limits_only(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    path = str(tmp_path)
    key = probe_memo.name(path, memory=64, kind="packed")
    assert probe_memo.recall(key) is None
    probe_memo.store(key, (65536, 0, 0), (2_300_000_000, 17612))
    assert probe_memo.recall(key) == ((65536, 0, 0), (2_300_000_000, 17612), 0)
    assert probe_memo.recall(probe_memo.name(path, memory=128, kind="packed")) is None


def test_a_changed_setting_that_touches_the_prefill_makes_another_name(
    tmp_path, monkeypatch
):
    path = str(tmp_path)
    before = probe_memo.name(path)
    monkeypatch.setenv("YUNSHU_MLX_INT8_QMM", "on")
    assert probe_memo.name(path) != before
    monkeypatch.delenv("YUNSHU_MLX_INT8_QMM")
    monkeypatch.setenv("YUNSHU_PORT", "18999")
    assert probe_memo.name(path) == before


@pytest.mark.parametrize(
    ("measured_fixed", "per_context"),
    [(2_308_710_404, 17612), (838_737_928, 17612)],  # what the 27B and a 9B read
)
def test_the_unprobed_bound_is_above_what_probes_read(measured_fixed, per_context):
    fixed, slope = unmeasured_workspace(CONFIG)
    assert fixed > measured_fixed and slope > per_context
    assert fixed == PREFILL_STEP * 2816 * 512


def _engine(tmp_path, monkeypatch, *, beside: bool):
    eng = Engine.__new__(Engine)
    (tmp_path / "config.json").write_text("{}")
    eng._model_path, eng._config, eng._load_beside_work = str(tmp_path), CONFIG, beside
    eng._kv_format, eng._estream_resident, eng._calibration_idle_s = "bf16", 0.0, 0.0
    probes = []
    monkeypatch.setattr(eng, "_memory_total_bytes", lambda: 64 << 30)
    monkeypatch.setattr(eng, "_key_plan", lambda: SimpleNamespace(split_invariant=True))
    monkeypatch.setattr(
        eng, "_probe_memory", lambda *a: probes.append(a) or ((65536, 0, 0), (1000, 2))
    )
    monkeypatch.setattr(
        eng,
        "_gate_from",
        lambda measured, workspace, measure: SimpleNamespace(
            **dict.fromkeys(
                ("kv_per_token", "expand_per_token", "retained_per_token", "workspace_bound",
                 "cache_fixed", "flush_per_token", "ckpt_per_token", "ckpt_fixed", "ckpt_spans",
                 "prefill_span"), 0
            ),
            workspace=workspace,
        ),
    )  # fmt: skip
    return eng, probes


def test_the_second_load_probes_nothing(tmp_path, monkeypatch):
    eng, probes = _engine(tmp_path, monkeypatch, beside=False)
    assert eng._build_memory_gate(packed_chunk=512).workspace == (1000, 2)
    assert eng._build_memory_gate(packed_chunk=512).workspace == (1000, 2)
    assert len(probes) == 1


def test_a_load_beside_replies_serves_on_the_bound_and_measures_when_idle(
    tmp_path, monkeypatch
):
    eng, probes = _engine(tmp_path, monkeypatch, beside=True)
    gate = eng._build_memory_gate(packed_chunk=512)
    assert probes == [] and gate.workspace == unmeasured_workspace(CONFIG)
    busy = [True, True, False]
    monkeypatch.setattr(eng, "_other_work", lambda: busy.pop(0) if busy else False)
    eng._batch_runner, eng._executor = SimpleNamespace(memory_gate=gate), None
    asyncio.run(eng._measure_when_idle())
    assert len(probes) == 1 and gate.workspace == (1000, 2)  # in place
    assert eng._probe_pending is None
