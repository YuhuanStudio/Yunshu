"""Equivalence of the arch/formats model-patch registry with the pre-move model_patches (HEAD before A5).

The EXPECTED table was generated (the Qwen3.5 yarn / dual-chunk entries were removed afterwards: they set flags nothing reads, a false claim) by running the old ``apply_model_patches`` from ``git show HEAD:
python/yunshu_engine/model_patches.py`` on each name with a rich config (every patch condition true) and with no
config; the literals are that output, not hand-written.
"""

import re
from types import SimpleNamespace

import pytest

from yunshu_engine.arch import formats
from yunshu_engine.model_patches import apply_model_patches

RICH = dict(
    kv_lora_rank=512,
    rope_scaling={"type": "yarn", "factor": 4.0},
    max_position_embeddings=131072,
    num_hidden_layers=28,
    attn_logit_softcapping=50.0,
    final_logit_softcapping=30.0,
)

EXPECTED = {
    "": {
        "rich": {"patches": [], "attrs": [], "tok": []},
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "3.5-qwen": {
        "rich": {
            "patches": [],
            "attrs": [],
            "tok": [],
        },
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "DeepSeek-V4-Flash": {
        "rich": {
            "patches": [
                "deepseek_chat_template",
                "deepseek_mla_cache",
                "deepseek_rope_scaling",
            ],
            "attrs": ["_yunshu_mla_mode", "_yunshu_rope_scaling"],
            "tok": ["_yunshu_original_template", "_yunshu_patched"],
        },
        "none": {
            "patches": ["deepseek_chat_template"],
            "attrs": [],
            "tok": ["_yunshu_original_template", "_yunshu_patched"],
        },
    },
    "Gemma-4-27B": {
        "rich": {
            "patches": ["gemma_attn_softcap", "gemma_final_softcap"],
            "attrs": ["_yunshu_attn_softcap", "_yunshu_final_softcap"],
            "tok": [],
        },
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "Qwen2.5-7B": {
        "rich": {"patches": [], "attrs": [], "tok": []},
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "Qwen3-5-9B": {
        "rich": {
            "patches": [],
            "attrs": [],
            "tok": [],
        },
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "Qwen3.5-7B": {
        "rich": {
            "patches": [],
            "attrs": [],
            "tok": [],
        },
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "Qwen3.5-deepseek": {
        "rich": {
            "patches": [
                "deepseek_chat_template",
                "deepseek_mla_cache",
                "deepseek_rope_scaling",
            ],
            "attrs": ["_yunshu_mla_mode", "_yunshu_rope_scaling"],
            "tok": ["_yunshu_original_template", "_yunshu_patched"],
        },
        "none": {
            "patches": ["deepseek_chat_template"],
            "attrs": [],
            "tok": ["_yunshu_original_template", "_yunshu_patched"],
        },
    },
    "Qwen3.8-27B": {
        "rich": {"patches": [], "attrs": [], "tok": []},
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "deepseek-qwen-3.5": {
        "rich": {
            "patches": [
                "deepseek_chat_template",
                "deepseek_mla_cache",
                "deepseek_rope_scaling",
            ],
            "attrs": ["_yunshu_mla_mode", "_yunshu_rope_scaling"],
            "tok": ["_yunshu_original_template", "_yunshu_patched"],
        },
        "none": {
            "patches": ["deepseek_chat_template"],
            "attrs": [],
            "tok": ["_yunshu_original_template", "_yunshu_patched"],
        },
    },
    "deepseek-v3": {
        "rich": {
            "patches": [
                "deepseek_chat_template",
                "deepseek_mla_cache",
                "deepseek_rope_scaling",
            ],
            "attrs": ["_yunshu_mla_mode", "_yunshu_rope_scaling"],
            "tok": ["_yunshu_original_template", "_yunshu_patched"],
        },
        "none": {
            "patches": ["deepseek_chat_template"],
            "attrs": [],
            "tok": ["_yunshu_original_template", "_yunshu_patched"],
        },
    },
    "gemma-4-9b": {
        "rich": {
            "patches": ["gemma_attn_softcap", "gemma_final_softcap"],
            "attrs": ["_yunshu_attn_softcap", "_yunshu_final_softcap"],
            "tok": [],
        },
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "gemma-qwen3.5": {
        "rich": {
            "patches": [],
            "attrs": [],
            "tok": [],
        },
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "glm-4-9b": {
        "rich": {"patches": [], "attrs": [], "tok": []},
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "llama-3-8b": {
        "rich": {"patches": [], "attrs": [], "tok": []},
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "qwen-3.5-x": {
        "rich": {
            "patches": [],
            "attrs": [],
            "tok": [],
        },
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "qwen3_5-7b": {
        "rich": {
            "patches": [],
            "attrs": [],
            "tok": [],
        },
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "qwen4-27b": {
        "rich": {"patches": [], "attrs": [], "tok": []},
        "none": {"patches": [], "attrs": [], "tok": []},
    },
    "unknown": {
        "rich": {"patches": [], "attrs": [], "tok": []},
        "none": {"patches": [], "attrs": [], "tok": []},
    },
}


def _run(name: str, rich: bool):
    cfg = SimpleNamespace(**RICH) if rich else None
    model = SimpleNamespace(config=cfg)
    tok = SimpleNamespace(chat_template="{{ messages }}")
    patches = apply_model_patches(model, tok, name)
    attrs = sorted(k for k in vars(model) if k.startswith("_yunshu"))
    tok_attrs = sorted(k for k in vars(tok) if k.startswith("_yunshu"))
    return patches, attrs, tok_attrs


@pytest.mark.parametrize("name", sorted(EXPECTED))
@pytest.mark.parametrize("label", ["rich", "none"])
def test_apply_matches_pre_move_behaviour(name: str, label: str) -> None:
    want = EXPECTED[name][label]
    patches, attrs, tok_attrs = _run(name, rich=label == "rich")
    assert patches == want["patches"]
    assert attrs == want["attrs"]
    assert tok_attrs == want["tok"]


def test_hint_keys_are_the_old_branch_order() -> None:
    # deepseek is checked before qwen3.5 before gemma: first match wins
    assert formats.match("model_patches", "deepseek-qwen3.5-gemma") == "deepseek"
    assert formats.match("model_patches", "qwen3.5-gemma") == "qwen35"
    assert formats.match("model_patches", "gemma-4-9b") == "gemma"
    assert formats.match("model_patches", "qwen2.5-7b") is None
    assert formats.match("model_patches", "") is None
    assert formats.match("model_patches", None) is None


def test_every_hint_key_has_a_patch_function() -> None:
    assert {key for _, key in formats.hints("model_patches")} == set(
        formats.table("model_patches")
    )


def test_hint_patterns_are_compiled() -> None:
    assert all(isinstance(p, re.Pattern) for p, _ in formats.hints("model_patches"))
