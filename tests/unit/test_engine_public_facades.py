"""Thin public facades the gateway uses instead of engine private names (MS-085); no behaviour of their own."""

from types import SimpleNamespace

from yunshu_engine import memory_admission, omni_engine
from yunshu_engine.checkpoint_kind import is_embedding_checkpoint
from yunshu_engine.engine import Engine
from yunshu_engine.modality_engine import ModalityEngine
from yunshu_engine.model_manager import _MODEL_TYPE_REMAP, canonical_model_type


def test_total_memory_bytes_is_the_hw_memsize_sysctl(monkeypatch):
    monkeypatch.setattr(
        memory_admission, "_sysctl_bytes", lambda n, s: (64 << 30).to_bytes(8, "little")
    )
    assert memory_admission.total_memory_bytes() == 64 << 30
    monkeypatch.setattr(memory_admission, "_sysctl_bytes", lambda n, s: None)
    assert memory_admission.total_memory_bytes() == 0


def test_omni_speaker_facades():
    assert omni_engine.speaker_names() == ["aiden", "chelsie", "ethan"]
    assert "alloy" in omni_engine.voice_alias_names()
    assert omni_engine.is_valid_speaker(" Ethan ") and omni_engine.is_valid_speaker(
        "NOVA"
    )
    assert not omni_engine.is_valid_speaker("nobody")


def test_canonical_model_type_applies_the_remap():
    for k, v in list(_MODEL_TYPE_REMAP.items())[:3]:
        assert canonical_model_type(k) == v
    assert canonical_model_type("qwen3_5") == _MODEL_TYPE_REMAP.get(
        "qwen3_5", "qwen3_5"
    )


def test_embedding_checkpoint_is_read_from_the_pooling_config(tmp_path):
    assert not is_embedding_checkpoint(str(tmp_path))
    (tmp_path / "1_Pooling").mkdir()
    (tmp_path / "1_Pooling" / "config.json").write_text("{}")
    assert is_embedding_checkpoint(str(tmp_path))
    assert not is_embedding_checkpoint(None)


class _Probe(ModalityEngine):
    @property
    def is_loaded(self):
        return False


def test_modality_engine_running_and_embedding_flags(tmp_path):
    (tmp_path / "1_Pooling").mkdir()
    (tmp_path / "1_Pooling" / "config.json").write_text("{}")
    e = _Probe(str(tmp_path))
    assert e.is_running is False and e.is_embedding_only is True
    e._running = True
    assert e.is_running is True


def test_engine_facades_without_a_load():
    e = object.__new__(Engine)
    e._running = True
    e._model_path = "/nonexistent/none"
    assert e.is_running is True and e.is_embedding_only is False
    # no tokenizer yet
    assert e.count_prompt_tokens([{"role": "user", "content": "x"}]) == 0
    e._tokenizer = SimpleNamespace(encode=lambda s: list(s))
    e._format_prompt = lambda messages, **k: "abc"
    assert e.count_prompt_tokens([]) == 3
    calls = [{"function": {"name": "f", "arguments": '{"a": 1}'}}]
    assert Engine.normalize_tool_calls(calls) == Engine._normalize_vlm_tool_calls(calls)
