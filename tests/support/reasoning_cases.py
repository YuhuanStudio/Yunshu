"""Tag syntax found on disk, plus the vLLM legacy formats Yunshu already accepts."""

from yunshu_engine import chat_profile, reasoning_parser

TAG_FORMATS = [
    ("Qwen3.8-27B", "<think>", "</think>", False),
    ("DeepSeek-R1", "<think>", "</think>", False),
    ("GLM-5.3", "<think>", "</think>", False),
    ("MiniMax-M2", "<think>", "</think>", False),
    ("Kimi-K2.6", "<think>", "</think>", False),
    ("gemma-4-e4b-it", "<|channel>", "<channel|>", True),
    ("gemma-4-e4b-it", "<start_think>", "</end_think>", False),
    ("Mistral-Small", "[THINK]", "[/THINK]", False),
    ("command-r", "<|START_THINKING|>", "<|END_THINKING|>", False),
    ("gpt-oss-20b", "[REASONING]", "[/REASONING]", False),
    ("checkpoint-ernie", "<ernie:think>", "</ernie:think>", False),
    ("checkpoint-hy", "<think:opensource>", "</think:opensource>", False),
]


def prepare_case(monkeypatch, model, opening, closing):
    if model.startswith("checkpoint-"):
        monkeypatch.setattr(reasoning_parser, "_CHECKPOINT", {})
        reasoning_parser.declare_reasoning_format(
            model,
            "",
            "unknown",
            profile=chat_profile.ChatProfile(
                reasoning_open=opening, reasoning_close=closing
            ),
        )
