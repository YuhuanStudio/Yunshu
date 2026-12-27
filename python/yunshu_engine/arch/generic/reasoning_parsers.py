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
    ReasoningOutput,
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


class KimiReasoningParser(QwenReasoningParser):
    """Kimi's leading <think> block (the prompt may supply its opening)."""

    def family_name(self) -> str:
        return "kimi"


class MiniMaxReasoningParser(QwenReasoningParser):
    """MiniMax's leading <think> block (the prompt may supply its opening)."""

    def family_name(self) -> str:
        return "minimax"


class GLMReasoningParser(ReasoningParser):
    """GLM-4/5: <think/>...</think/> with specific newline patterns."""

    _OPEN_RE = _THINK_OPEN
    _CLOSE_RE = _THINK_CLOSE

    def family_name(self) -> str:
        return "glm"


class HarmonyReasoningParser(ReasoningParser):
    """Harmony (gpt-oss, Yunmo-Next): ``<|start|>assistant<|channel|>analysis<|message|>...<|end|>`` then the ``final`` channel.

    ``analysis`` is reasoning, every other channel is the answer. A reply that starts inside the analysis channel (the
    generation prompt opened it) carries only the closing ``<|end|>``; a stop inside a header leaves a partial header at the
    end, which is dropped. Text without channel tokens falls back to the older ``[REASONING]...[/REASONING]`` markers."""

    _OPEN_RE = _REASONING_OPEN
    _CLOSE_RE = _REASONING_CLOSE
    _HEADER = re.compile(
        r"(?:<\|start\|>[^<]*)?<\|channel\|>([A-Za-z_]+)[^<]*?<\|message\|>"
    )
    _BOUNDARY = re.compile(
        r"<\|end\|>|<\|return\|>|<\|call\|>|<\|start\|>|<\|channel\|>"
    )
    _DANGLING = re.compile(
        r"(?:<\|start\|>[^<]*)?(?:<\|channel\|>[^<]*)?(?:<\|?[a-z]*)?$"
    )
    _FRAMED = re.compile(r"<\|(?:channel|message|start|end|return|call)\|>")

    def family_name(self) -> str:
        return "harmony"

    _TOKENS = (
        "<|start|>",
        "<|channel|>",
        "<|message|>",
        "<|end|>",
        "<|return|>",
        "<|call|>",
    )

    def _drop_partial_token(self, text: str) -> str:
        """A stream cut inside a protocol token (``<|ret``) leaves its first characters at the end."""
        for n in range(min(len(text), 11), 1, -1):
            tail = text[-n:]
            if any(t.startswith(tail) and t != tail for t in self._TOKENS):
                return text[:-n]
        return text

    def parse(self, text: str, *, prompt_opens_think: bool = False) -> ReasoningOutput:
        text = self._drop_partial_token(text)
        if not self._FRAMED.search(text):
            return super().parse(text, prompt_opens_think=prompt_opens_think)
        text = self._DANGLING.sub("", text) if not text.endswith("|>") else text
        reasoning: list[str] = []
        content: list[str] = []
        headers = list(self._HEADER.finditer(text))
        lead = text[: headers[0].start()] if headers else text
        if headers and lead.strip():
            # the prompt opened the analysis channel: its text runs to the first end token
            cut = self._BOUNDARY.search(lead)
            reasoning.append((lead[: cut.start()] if cut else lead).strip())
        elif not headers:
            cut = self._BOUNDARY.search(lead)
            (reasoning if prompt_opens_think else content).append(
                lead[: cut.start()] if cut else lead
            )
        for m in headers:
            stop = self._BOUNDARY.search(text, m.end())
            body = text[m.end() : stop.start() if stop else len(text)]
            (reasoning if m.group(1) == "analysis" else content).append(
                body.strip() if m.group(1) == "analysis" else body
            )
        reasoning_text = "\n".join(r for r in reasoning if r)
        answer = self._FRAMED.sub("", "".join(content)).strip()
        return ReasoningOutput(
            content=answer,
            reasoning=reasoning_text or None,
            reasoning_tokens=max(1, len(reasoning_text) // 4) if reasoning_text else 0,
        )


class GemmaReasoningParser(ReasoningParser):
    """Gemma4: <start_think/>...</end_think/> tags."""

    # Channel tokens are structural even after visible answer text.
    LEADING_BLOCK_ONLY = False

    # Gemma 4 text form: <|channel>thought\n ... <channel|> (vLLM tests/reasoning/
    # test_gemma4_reasoning_parser.py); the older <start_think> form stays accepted.
    _OPEN_RE = re.compile(r"<start_think\s*(?:/\s*)?>|<\|channel>(?:thought\n)?")
    _CLOSE_RE = re.compile(r"</end_think\s*(?:/\s*)?>|<channel\|>")

    def family_name(self) -> str:
        return "gemma"


class MistralReasoningParser(ReasoningParser):
    """Mistral/Codestral: [THINK]...[/THINK] markers."""

    LEADING_BLOCK_ONLY = False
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

    LEADING_BLOCK_ONLY = False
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
    "kimi": KimiReasoningParser,
    "minimax": MiniMaxReasoningParser,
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


def declared_family(template: str, model_type: str) -> str | None:
    """The parser family the checkpoint declares: the reasoning markers its chat template writes, else its
    ``model_type``; None when neither says (the name is then the last resort)."""
    if "<|channel|>" in template and "<|message|>" in template:
        return "harmony"
    for marker, family in _TEMPLATE_MARKERS:
        if marker in template:
            return family
    for prefix, family in _MODEL_TYPES:
        if model_type.startswith(prefix):
            return family
    # a template that writes think tags, on an architecture that names no family of its own
    if "<think>" in template:
        return "llama" if model_type in ("llama", "mllama") else "generic"
    return None


_TEMPLATE_MARKERS: tuple[tuple[str, str], ...] = (
    ("<|channel>", "gemma"),
    ("<start_think", "gemma"),
    ("[THINK]", "mistral"),
    ("<|START_THINKING|>", "cohere"),
)
# architectures that are one family (``llama`` / ``mistral`` are shared by unrelated finetunes: not here)
_MODEL_TYPES: tuple[tuple[str, str], ...] = (
    ("qwen", "qwen"),
    ("deepseek", "deepseek"),
    ("kimi", "kimi"),
    ("moonshot", "kimi"),
    ("minimax", "minimax"),
    ("glm", "glm"),
    ("gemma", "gemma"),
    ("gpt_oss", "harmony"),
    ("yunmo", "harmony"),
    ("internvl", "internvl"),
    ("phi3", "phi"),
    ("phi4", "phi"),
    ("cohere", "cohere"),
)


_MODEL_FAMILY_HINTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"qwen", re.IGNORECASE), "qwen"),
    (re.compile(r"deepseek", re.IGNORECASE), "deepseek"),
    (re.compile(r"kimi|moonshot", re.IGNORECASE), "kimi"),
    (re.compile(r"minimax", re.IGNORECASE), "minimax"),
    (re.compile(r"glm", re.IGNORECASE), "glm"),
    (re.compile(r"gemma", re.IGNORECASE), "gemma"),
    (re.compile(r"harmony|gpt.?oss|yunmo", re.IGNORECASE), "harmony"),
    (re.compile(r"mistral|codestral|mixtral|pixtral", re.IGNORECASE), "mistral"),
    (re.compile(r"phi[-_.]?[34]", re.IGNORECASE), "phi"),
    (re.compile(r"command[-_.]?r|cohere", re.IGNORECASE), "cohere"),
    (re.compile(r"llama", re.IGNORECASE), "llama"),
    (re.compile(r"intern[-_.]?vl", re.IGNORECASE), "internvl"),
]
