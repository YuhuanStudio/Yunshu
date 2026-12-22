"""Per-family chat-message adapters and the model-name hints that select them (data owned by the family declarations)."""

from __future__ import annotations

import re

from yunshu_engine.message_adapter import (
    GenericMessageAdapter,
    MessageAdapter,
    _has_media,
    _join_content,
    _prepend_text,
    place_instructions,
)


class HarmonyMessageAdapter(MessageAdapter):
    """Harmony/gpt_oss: Restructure messages with system-level directives.

    Harmony models expect:
    - System messages as top-level 'developer' role directives
    - Tool results wrapped in 'tool' role messages
    - Specific whitespace handling in multi-turn
    """

    def adapt(self, messages: list[dict]) -> list[dict]:
        adapted = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                adapted.append(
                    {
                        "role": "developer",
                        "content": content,
                    }
                )
            elif role == "tool":
                tool_msg = {
                    "role": "tool",
                    "content": content,
                    "tool_call_id": msg.get("tool_call_id", ""),
                }
                if msg.get("name"):
                    tool_msg["name"] = msg["name"]
                adapted.append(tool_msg)
            elif role == "assistant":
                new_msg = {"role": "assistant", "content": content}
                if msg.get("tool_calls"):
                    new_msg["tool_calls"] = msg["tool_calls"]
                adapted.append(new_msg)
            else:
                adapted.append(dict(msg))
        return adapted

    def family_name(self) -> str:
        return "harmony"


class Gemma4MessageAdapter(MessageAdapter):
    """Gemma4: Special system message handling + turn structure.

    Gemma4 models expect:
    - System message merged into first user turn as context
    - Strict alternation (no consecutive same-role messages)
    - Tool calls as function_call blocks in assistant messages
    """

    @staticmethod
    def _extract_text(content) -> str:
        """Extract plain text from content, handling list-format multi-part."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part.get("text", ""))
                elif isinstance(part, str):
                    parts.append(part)
            return "\n".join(parts)
        return str(content)

    def adapt(self, messages: list[dict]) -> list[dict]:
        adapted: list[dict] = []
        system_prefix = ""
        prev_role = None

        for msg in messages:
            role = msg.get("role", "user")
            raw = msg.get("content", "")
            # Media parts (images, audio, video) must reach the template; only
            # text-only content is flattened.
            content = raw if _has_media(raw) else self._extract_text(raw)

            if role == "system":
                content = self._extract_text(raw)
                # ACCUMULATE multiple system messages — the old
                # `system_prefix = content` overwrote, so with ≥2 system msgs (e.g. a
                # cached_content context doc prepended ahead of the request's own system
                # message) all but the LAST were silently dropped. Gemma-4 is the flagship
                # model + the cached_content→Gemma path is exactly explicit_cache's purpose.
                system_prefix = (
                    f"{system_prefix}\n\n{content}" if system_prefix else content
                )
                # A system message is a TURN BOUNDARY — reset prev_role so a
                # following user/assistant isn't merged into the one BEFORE the system msg.
                # The old code left prev_role unchanged, so [user, system, user] collapsed
                # the two user turns into one merged turn (silent structure loss on the
                # flagship Gemma-4 path; mid-conversation system messages are common).
                prev_role = "system"
                continue

            if role == "user" and system_prefix and not adapted:
                content = _prepend_text(content, system_prefix)
                system_prefix = ""

            # Merge consecutive same-role messages (but only plain text;
            # if the current or previous message carries structured fields
            # like tool_calls or reasoning_content, keep them separate).
            if (
                role == prev_role
                and adapted
                and role in ("user", "assistant")
                and not msg.get("tool_calls")
                and not msg.get("reasoning_content")
                and not adapted[-1].get("tool_calls")
                and not adapted[-1].get("reasoning_content")
            ):
                last = adapted[-1]
                last["content"] = _join_content(last.get("content", ""), content)
                continue

            new_msg = {"role": role, "content": content}
            if role == "assistant":
                if msg.get("tool_calls"):
                    new_msg["tool_calls"] = msg["tool_calls"]
                if msg.get("reasoning_content"):
                    new_msg["reasoning_content"] = msg["reasoning_content"]
            if role == "tool":
                new_msg["tool_call_id"] = msg.get("tool_call_id", "")
                if msg.get("name"):
                    new_msg["name"] = msg["name"]

            adapted.append(new_msg)
            prev_role = role

        # Ensure starts with user
        if adapted and adapted[0]["role"] != "user":
            adapted.insert(0, {"role": "user", "content": ""})

        # If system_prefix was never consumed (no user messages), surface it.
        # With turns present, prepend to the first; with NO turns at all (a
        # system-only "begin in this persona" request), INJECT a user turn carrying it —
        # the old `system_prefix and adapted` guard dropped the orphan system_prefix when
        # adapted was [], so adapt() returned [], the Gemma template raised on the empty
        # message list → plaintext fallback → the system prompt was 100% lost.
        if system_prefix:
            if adapted:
                adapted[0]["content"] = _prepend_text(
                    adapted[0]["content"], system_prefix
                )
            else:
                adapted.append({"role": "user", "content": system_prefix})

        return adapted

    def family_name(self) -> str:
        return "gemma4"


class DeepSeekMessageAdapter(MessageAdapter):
    """DeepSeek V4: Chat template patches for proper formatting.

    DeepSeek models benefit from:
    - Preserving tool call structure exactly as-is
    - Ensuring system message is first if present
    - Trimming trailing whitespace from content
    """

    def adapt(self, messages: list[dict]) -> list[dict]:
        adapted = []
        has_system = False

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            # Trim trailing whitespace from string content
            if isinstance(content, str):
                content = content.rstrip()

            new_msg = {"role": role, "content": content}

            if role == "system":
                has_system = True
            if role == "assistant" and msg.get("tool_calls"):
                new_msg["tool_calls"] = msg["tool_calls"]
            if role == "tool":
                new_msg["tool_call_id"] = msg.get("tool_call_id", "")
                if msg.get("name"):
                    new_msg["name"] = msg["name"]

            adapted.append(new_msg)

        # System must be first
        if has_system and adapted and adapted[0]["role"] != "system":
            sys_msgs = [m for m in adapted if m["role"] == "system"]
            other = [m for m in adapted if m["role"] != "system"]
            adapted = sys_msgs + other

        return adapted

    def family_name(self) -> str:
        return "deepseek"


class QwenMessageAdapter(MessageAdapter):
    """Qwen 3.5: Attention patch compatibility formatting.

    Qwen 3.5 models benefit from:
    - Preserving thinking/reasoning in assistant turns
    - Proper tool call formatting
    """

    def adapt(self, messages: list[dict]) -> list[dict]:
        adapted = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            new_msg = {"role": role, "content": content}

            if role == "assistant":
                if msg.get("tool_calls"):
                    new_msg["tool_calls"] = msg["tool_calls"]
                if msg.get("reasoning_content"):
                    new_msg["reasoning_content"] = msg["reasoning_content"]
            if role == "tool":
                new_msg["tool_call_id"] = msg.get("tool_call_id", "")
                if msg.get("name"):
                    new_msg["name"] = msg["name"]

            adapted.append(new_msg)

        return place_instructions(adapted)

    def family_name(self) -> str:
        return "qwen"


class MistralMessageAdapter(MessageAdapter):
    """Mistral/Codestral: Strict role alternation, no system role.

    Mistral models expect:
    - No system role (merge into first user turn)
    - Strict user/assistant alternation (insert empty turns if needed)
    - Tool calls as function_call blocks
    """

    def adapt(self, messages: list[dict]) -> list[dict]:
        adapted = []
        system_prefix = ""

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                system_prefix = (
                    (system_prefix + "\n\n" + content).strip()
                    if system_prefix
                    else content
                )
                continue

            new_msg = {"role": role, "content": content}

            if role == "assistant":
                if msg.get("tool_calls"):
                    new_msg["tool_calls"] = msg["tool_calls"]
                if msg.get("reasoning_content"):
                    new_msg["reasoning_content"] = msg["reasoning_content"]
            if role == "tool":
                new_msg["tool_call_id"] = msg.get("tool_call_id", "")
                if msg.get("name"):
                    new_msg["name"] = msg["name"]

            adapted.append(new_msg)

        # Merge system prefix into first user message. A system-only request (no
        # user/assistant turns) must still surface the system prompt — inject a user turn
        # carrying it, else adapted stays [] → Mistral template raise → plaintext fallback →
        # system prompt lost (same drop-on-empty as the Gemma4 sibling).
        if system_prefix:
            if adapted:
                first = adapted[0]
                if first["role"] == "user":
                    first["content"] = _prepend_text(first["content"], system_prefix)
                else:
                    adapted.insert(0, {"role": "user", "content": system_prefix})
            else:
                adapted.append({"role": "user", "content": system_prefix})

        # Ensure strict alternation starting with user
        if adapted and adapted[0]["role"] != "user":
            adapted.insert(0, {"role": "user", "content": ""})

        alternated = []
        for msg in adapted:
            role = msg["role"]
            # Tool messages are passthrough — they don't participate in alternation
            if role == "tool":
                alternated.append(msg)
                continue
            if (
                alternated
                and alternated[-1]["role"] == role
                and role in ("user", "assistant")
            ):
                # Insert empty opposite turn
                opposite = "assistant" if role == "user" else "user"
                alternated.append({"role": opposite, "content": ""})
            alternated.append(msg)

        return alternated

    def family_name(self) -> str:
        return "mistral"


class MistralSystemSlotAdapter(MistralMessageAdapter):
    """Mistral templates with their own system slot (``[SYSTEM_PROMPT]``): the leading system message stays a system
    message, and the turns after it get the same alternation repair, which the template still demands."""

    def adapt(self, messages: list[dict]) -> list[dict]:
        lead = 0
        while lead < len(messages) and messages[lead].get("role") == "system":
            lead += 1
        turns = messages[lead:]
        if not lead or not turns:
            return super().adapt(messages)
        system = messages[0].get("content", "")
        for more in messages[1:lead]:
            system = _join_content(system, more.get("content", ""))
        return [{"role": "system", "content": system}, *super().adapt(turns)]

    def family_name(self) -> str:
        return "mistral-system"


class PhiMessageAdapter(MessageAdapter):
    """Phi-3/4: System-first with tool call and reasoning support.

    Phi models expect:
    - System message must come first if present
    - Tool results must include tool_call_id
    - Reasoning content preserved in assistant turns
    """

    def adapt(self, messages: list[dict]) -> list[dict]:
        adapted = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            new_msg = {"role": role, "content": content}

            if role == "assistant":
                if msg.get("tool_calls"):
                    new_msg["tool_calls"] = msg["tool_calls"]
                if msg.get("reasoning_content"):
                    new_msg["reasoning_content"] = msg["reasoning_content"]
            if role == "tool":
                new_msg["tool_call_id"] = msg.get("tool_call_id", "")
                if msg.get("name"):
                    new_msg["name"] = msg["name"]

            adapted.append(new_msg)

        # System must be first if present
        sys_msgs = [m for m in adapted if m["role"] == "system"]
        other = [m for m in adapted if m["role"] != "system"]
        return sys_msgs + other

    def family_name(self) -> str:
        return "phi"


class CohereMessageAdapter(MessageAdapter):
    """Cohere Command-R: Tool call formatting with reasoning support.

    Command-R models expect:
    - Tool calls wrapped in specific format
    - System messages preserved as-is (Cohere supports system role)
    - Reasoning content in assistant turns
    """

    def adapt(self, messages: list[dict]) -> list[dict]:
        adapted = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            new_msg = {"role": role, "content": content}

            if role == "assistant":
                if msg.get("tool_calls"):
                    new_msg["tool_calls"] = msg["tool_calls"]
                if msg.get("reasoning_content"):
                    new_msg["reasoning_content"] = msg["reasoning_content"]
            if role == "tool":
                new_msg["tool_call_id"] = msg.get("tool_call_id", "")
                if msg.get("name"):
                    new_msg["name"] = msg["name"]

            adapted.append(new_msg)

        return adapted

    def family_name(self) -> str:
        return "cohere"


class LLamaMessageAdapter(MessageAdapter):
    """LLaMA 3/4: System message handling with tool call support.

    LLaMA models expect:
    - System messages supported (native in LLaMA 3+)
    - Tool calls with function format
    - BOS/EOS handled by tokenizer
    """

    def adapt(self, messages: list[dict]) -> list[dict]:
        adapted = []
        has_system = False

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            new_msg = {"role": role, "content": content}

            if role == "system":
                has_system = True

            if role == "assistant":
                if msg.get("tool_calls"):
                    new_msg["tool_calls"] = msg["tool_calls"]
                if msg.get("reasoning_content"):
                    new_msg["reasoning_content"] = msg["reasoning_content"]
            if role == "tool":
                new_msg["tool_call_id"] = msg.get("tool_call_id", "")
                if msg.get("name"):
                    new_msg["name"] = msg["name"]

            adapted.append(new_msg)

        # System must be first
        if has_system and adapted and adapted[0]["role"] != "system":
            sys_msgs = [m for m in adapted if m["role"] == "system"]
            other = [m for m in adapted if m["role"] != "system"]
            adapted = sys_msgs + other

        return adapted

    def family_name(self) -> str:
        return "llama"


class InternVLMessageAdapter(MessageAdapter):
    """InternVL: Vision-language message formatting.

    InternVL models expect:
    - Image tokens as <img> placeholders in content
    - System messages supported
    - Multi-part content with image_url type
    """

    def adapt(self, messages: list[dict]) -> list[dict]:
        adapted = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            new_msg = {"role": role, "content": content}

            if role == "assistant":
                if msg.get("tool_calls"):
                    new_msg["tool_calls"] = msg["tool_calls"]
                if msg.get("reasoning_content"):
                    new_msg["reasoning_content"] = msg["reasoning_content"]
            if role == "tool":
                new_msg["tool_call_id"] = msg.get("tool_call_id", "")
                if msg.get("name"):
                    new_msg["name"] = msg["name"]

            adapted.append(new_msg)

        return adapted

    def family_name(self) -> str:
        return "internvl"


class GLMMessageAdapter(MessageAdapter):
    """GLM-4/5: System message handling with tool call support.

    GLM models expect:
    - System messages supported
    - Tool calls with function format
    - Observation tags for tool results
    """

    def adapt(self, messages: list[dict]) -> list[dict]:
        adapted = []
        has_system = False

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            new_msg = {"role": role, "content": content}

            if role == "system":
                has_system = True

            if role == "assistant":
                if msg.get("tool_calls"):
                    new_msg["tool_calls"] = msg["tool_calls"]
                if msg.get("reasoning_content"):
                    new_msg["reasoning_content"] = msg["reasoning_content"]
            if role == "tool":
                new_msg["tool_call_id"] = msg.get("tool_call_id", "")
                if msg.get("name"):
                    new_msg["name"] = msg["name"]

            adapted.append(new_msg)

        # System must be first
        if has_system and adapted and adapted[0]["role"] != "system":
            sys_msgs = [m for m in adapted if m["role"] == "system"]
            other = [m for m in adapted if m["role"] != "system"]
            adapted = sys_msgs + other

        return adapted

    def family_name(self) -> str:
        return "glm"


_REGISTRY: dict[str, type[MessageAdapter]] = {
    "harmony": HarmonyMessageAdapter,
    "gemma4": Gemma4MessageAdapter,
    "deepseek": DeepSeekMessageAdapter,
    "qwen": QwenMessageAdapter,
    "mistral": MistralMessageAdapter,
    "mistral-system": MistralSystemSlotAdapter,
    "phi": PhiMessageAdapter,
    "cohere": CohereMessageAdapter,
    "llama": LLamaMessageAdapter,
    "internvl": InternVLMessageAdapter,
    "glm": GLMMessageAdapter,
    "generic": GenericMessageAdapter,
}


def declared_family(template: str, model_type: str) -> str | None:
    """The message adapter the checkpoint declares: an owned chat protocol by ``model_type``, else the turn markers
    of its chat template, else its ``model_type``; None when neither says (the name is then the last resort)."""
    if model_type in _OWN_PROTOCOL:
        return "generic"
    if "<|channel|>" in template and "<|message|>" in template:
        return "harmony"
    for marker, family in _TEMPLATE_MARKERS:
        if marker in template:
            return family
    for prefix, family in _MODEL_TYPES:
        if model_type.startswith(prefix):
            return family
    return None


# families whose chat encoder owns the protocol: nothing is reshaped for them
_OWN_PROTOCOL = ("yunmo_next",)
# in order: a template with its own system slot keeps the system message where it is
_TEMPLATE_MARKERS: tuple[tuple[str, str], ...] = (
    ("<|turn>", "gemma4"),
    ("<｜User｜>", "deepseek"),
    ("<|start_header_id|>", "llama"),
    ("<<SYS>>", "llama"),
    ("[SYSTEM_PROMPT]", "mistral-system"),
    ("[INST]", "mistral"),
    ("<|START_OF_TURN_TOKEN|>", "cohere"),
    ("<|observation|>", "glm"),
)
_MODEL_TYPES: tuple[tuple[str, str], ...] = (
    ("qwen", "qwen"),
    ("gemma4", "gemma4"),
    ("gemma", "generic"),
    ("deepseek", "deepseek"),
    ("glm", "glm"),
    ("gpt_oss", "harmony"),
    ("internvl", "internvl"),
    ("phi3", "phi"),
    ("phi4", "phi"),
    ("cohere", "cohere"),
)


_MODEL_FAMILY_HINTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"harmony|gpt.?oss", re.IGNORECASE), "harmony"),
    (re.compile(r"gemma.?[4-9]", re.IGNORECASE), "gemma4"),
    (re.compile(r"deepseek", re.IGNORECASE), "deepseek"),
    (re.compile(r"qwen", re.IGNORECASE), "qwen"),
    (re.compile(r"mistral|codestral|mixtral|pixtral", re.IGNORECASE), "mistral"),
    (re.compile(r"phi[-_.]?[34]", re.IGNORECASE), "phi"),
    (re.compile(r"command[-_.]?r|cohere", re.IGNORECASE), "cohere"),
    (re.compile(r"llama", re.IGNORECASE), "llama"),
    (re.compile(r"intern[-_.]?vl", re.IGNORECASE), "internvl"),
    (re.compile(r"glm", re.IGNORECASE), "glm"),
]
