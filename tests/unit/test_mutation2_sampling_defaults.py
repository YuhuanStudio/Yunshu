"""Kill tests for yunshu_engine/sampling_defaults.py (pure python, no mlx)."""

from __future__ import annotations

import json

import pytest

from yunshu_engine import sampling_defaults as sd


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """Policy 'model', no bundled profile file, fresh module caches."""
    monkeypatch.setattr(sd, "_policy", lambda: "model")
    monkeypatch.setattr(sd, "PROFILES_PATH", tmp_path / "no_profiles.json")
    monkeypatch.setattr(sd, "_PROFILES", None)
    monkeypatch.setattr(sd, "_MODE_CACHE", {})
    return tmp_path


def test_valid_rejects_nan_for_every_field():
    assert sd._valid("temperature", float("nan")) is None
    assert sd._valid("top_k", float("nan")) is None
    assert sd._valid("temperature", 0.7) == 0.7


def test_generation_config_values_are_read(tmp_path):
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"temperature": 0.75, "top_p": 0.9})
    )
    assert sd.read_generation_config(tmp_path) == {"temperature": 0.75, "top_p": 0.9}


def test_load_profiles_parses_once_per_file_version(monkeypatch, clean):
    p = clean / "profiles.json"
    p.write_text(json.dumps({"profiles": []}))
    monkeypatch.setattr(sd, "PROFILES_PATH", p)
    calls = []
    real = json.loads
    monkeypatch.setattr(
        sd.json, "loads", lambda s, *a, **k: (calls.append(1), real(s, *a, **k))[1]
    )
    sd.load_profiles()
    sd.load_profiles()
    assert len(calls) == 1


def test_load_profiles_first_call_with_default_path_does_not_crash(clean):
    p = clean / "profiles.json"
    p.write_text(
        json.dumps({"profiles": [{"names": ["m"], "thinking": {"temperature": 0.6}}]})
    )
    sd.PROFILES_PATH = p  # the module global, read at call time
    assert sd._PROFILES is None
    out = sd.load_profiles()
    assert out and out[0]["names"] == ["m"]


def test_defaults_by_mode_reports_matched_profile_under_model_policy(clean):
    p = clean / "profiles.json"
    p.write_text(
        json.dumps(
            {
                "profiles": [
                    {
                        "names": ["tmpmodel"],
                        "source_url": "u",
                        "read": "r",
                        "thinking": {"temperature": 0.6},
                    }
                ]
            }
        )
    )
    sd.PROFILES_PATH = p
    model = clean / "tmpmodel"
    model.mkdir()
    d = sd.defaults_by_mode(model)
    assert d["profile"] is not None and d["profile"]["names"] == ["tmpmodel"]
    assert d["thinking"]["temperature"] == {"value": 0.6, "source": "model_card"}


def test_keeps_one_token_top_k_one():
    assert sd.keeps_one_token(1, None) is True
    assert sd.keeps_one_token(0, None) is False


def test_keeps_one_token_min_p_one():
    assert sd.keeps_one_token(None, 1.0) is True
    assert sd.keeps_one_token(None, 0.99) is False


def test_keeps_one_token_top_k_is_not_top_k_two_or_min_p_gt_one_only():
    assert sd.keeps_one_token(2, 0.5) is False


def test_effective_temperature_keeps_request_when_filters_do_not_keep_one():
    assert sd.effective_temperature(0.7, 2, 0.5) == 0.7
    assert sd.effective_temperature(0.7, 1, 0.0) == 0.0


def test_fill_sampling_greedy_keeps_card_values_except_penalties(clean):
    model = clean / "m"
    model.mkdir()
    (model / "generation_config.json").write_text(
        json.dumps({"top_p": 0.8, "presence_penalty": 1.5})
    )
    values = {
        "temperature": 0,
        "top_p": None,
        "top_k": None,
        "min_p": None,
        "repetition_penalty": None,
        "presence_penalty": None,
        "frequency_penalty": None,
    }
    report = sd.fill_sampling(values, model, "non_thinking")
    assert values["top_p"] == 0.8  # not a penalty: stays the card's value under greedy
    assert (
        values["presence_penalty"] == 0.0
    )  # penalties fall back to the API default under greedy
    assert report["top_p"] == {"value": 0.8, "source": "generation_config"}


def test_default_mode_cache_recomputes_when_template_changes(clean):
    model = clean / "tmpm"
    model.mkdir()
    tpl = model / "chat_template.jinja"
    tpl.write_text("plain template without reasoning markers " * 3)
    assert sd.default_mode(model) == "non_thinking"
    tpl.write_text(
        "{%- if enable_thinking is undefined or enable_thinking is true %}<think>{%- endif %}"
        "{{ messages }} plus filler padding to change the file size " * 2
    )
    assert sd.default_mode(model) == "thinking"


def test_default_mode_first_probe_of_a_new_model_dir(clean):
    model = clean / "fresh"
    model.mkdir()
    (model / "tokenizer_config.json").write_text("{}")
    assert sd.default_mode(model) == "non_thinking"
