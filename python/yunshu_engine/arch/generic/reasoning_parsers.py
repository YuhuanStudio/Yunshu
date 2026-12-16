"""Per-family reasoning-format parsers and the model-name hints that select them (data owned by the family declarations)."""

from __future__ import annotations

import re

from yunshu_engine.reasoning_parser import (
    _BRACKET_THINK_CLOSE,
    _BRACKET_THINK_OPEN,
    _REASONING_CLOSE,
    _REASONING_OPEN,
    _THINK_CLOSE,
    _THINK_OPEN,
    GenericReasoningParser,
    ReasoningParser,
)

_COHERE_OPEN = re.compile(r"<\|START_THINKING\|>", re.DOTALL)
_COHERE_CLOSE = re.compile(r"<\|END_THINKING\|>", re.DOTALL)


class QwenReasoningParser(ReasoningParser):
    """Qwen3/3.5/4: <think/>...</think/> tags, one leading block per turn."""

    _OPEN_RE = _THINK_OPEN
    _CLOSE_RE = _THINK_CLOSE
    # Qwen3.x and Qwen4 chat templates put the reasoning of a turn in one
    # leading block: a tag later in the output is text the model wrote (code
    # handling such tags), not a reasoning boundary (omlx 6e7b5854/70317133).
    LEADING_BLOCK_ONLY = True

    def family_name(self) -> str:
        return "qwen"


class DeepSeekReasoningParser(ReasoningParser):
    """DeepSeek-R1/V3: <think/>...</think/> with varied whitespace."""

    _OPEN_RE = _THINK_OPEN
    _CLOSE_RE = _THINK_CLOSE

    def family_name(self) -> str:
        return "deepseek"


class GLMReasoningParser(ReasoningParser):
    """GLM-4/5: <think/>...</think/> with specific newline patterns."""

    _OPEN_RE = _THINK_OPEN
    _CLOSE_RE = _THINK_CLOSE

    def family_name(self) -> str:
        return "glm"


class HarmonyReasoningParser(ReasoningParser):
    """Harmony/gpt_oss: [REASONING]...[/REASONING] markers."""

    _OPEN_RE = _REASONING_OPEN
    _CLOSE_RE = _REASONING_CLOSE

    def family_name(self) -> str:
        return "harmony"


class GemmaReasoningParser(ReasoningParser):
    """Gemma4: <start_think/>...</end_think/> tags."""

    # Gemma 4 text form: <|channel>thought\n ... <channel|> (vLLM tests/reasoning/
    # test_gemma4_reasoning_parser.py); the older <start_think> form stays accepted.
    _OPEN_RE = re.compile(r"<start_think\s*(?:/\s*)?>|<\|channel>(?:thought\n)?")
    _CLOSE_RE = re.compile(r"</end_think\s*(?:/\s*)?>|<channel\|>")

    def family_name(self) -> str:
        return "gemma"


class MistralReasoningParser(ReasoningParser):
    """Mistral/Codestral: [THINK]...[/THINK] markers."""

    _OPEN_RE = _BRACKET_THINK_OPEN
    _CLOSE_RE = _BRACKET_THINK_CLOSE

    def family_name(self) -> str:
        return "mistral"


class PhiReasoningParser(ReasoningParser):
    """Phi-3/4: <think/>...</think/> tags."""

    _OPEN_RE = _THINK_OPEN
    _CLOSE_RE = _THINK_CLOSE

    def family_name(self) -> str:
        return "phi"


class CohereReasoningParser(ReasoningParser):
    """Cohere Command-R: <|START_THINKING|>...<|END_THINKING|> markers."""

    _OPEN_RE = _COHERE_OPEN
    _CLOSE_RE = _COHERE_CLOSE

    def family_name(self) -> str:
        return "cohere"


class LLamaReasoningParser(ReasoningParser):
    """LLaMA 3/4: <think/>...</think/> tags."""

    _OPEN_RE = _THINK_OPEN
    _CLOSE_RE = _THINK_CLOSE

    def family_name(self) -> str:
        return "llama"


class InternVLReasoningParser(ReasoningParser):
    """InternVL: <think/>...</think/> tags with image context markers."""

    _OPEN_RE = _THINK_OPEN
    _CLOSE_RE = _THINK_CLOSE

    def family_name(self) -> str:
        return "internvl"


_REGISTRY: dict[str, type[ReasoningParser]] = {
    "qwen": QwenReasoningParser,
    "deepseek": DeepSeekReasoningParser,
    "glm": GLMReasoningParser,
    "harmony": HarmonyReasoningParser,
    "gemma": GemmaReasoningParser,
    "mistral": MistralReasoningParser,
    "phi": PhiReasoningParser,
    "cohere": CohereReasoningParser,
    "llama": LLamaReasoningParser,
    "internvl": InternVLReasoningParser,
    "generic": GenericReasoningParser,
}


_MODEL_FAMILY_HINTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"qwen", re.IGNORECASE), "qwen"),
    (re.compile(r"deepseek", re.IGNORECASE), "deepseek"),
    (re.compile(r"glm", re.IGNORECASE), "glm"),
    (re.compile(r"gemma", re.IGNORECASE), "gemma"),
    (re.compile(r"harmony|gpt.?oss", re.IGNORECASE), "harmony"),
    (re.compile(r"mistral|codestral|mixtral|pixtral", re.IGNORECASE), "mistral"),
    (re.compile(r"phi[-_.]?[34]", re.IGNORECASE), "phi"),
    (re.compile(r"command[-_.]?r|cohere", re.IGNORECASE), "cohere"),
    (re.compile(r"llama", re.IGNORECASE), "llama"),
    (re.compile(r"intern[-_.]?vl", re.IGNORECASE), "internvl"),
]
