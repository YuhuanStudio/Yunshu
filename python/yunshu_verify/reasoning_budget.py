"""Models whose reasoning cannot be switched off (catalog trait ``reasoning_cannot_disable``) and the token budget of cells that expect content.

Inkling-2-Mini's lowest effort still reasons first. A cell that asks for 4 - 64 output tokens then gets an empty ``content`` with finish "length" and a full
``reasoning_content``: 39 of 60 cells FAILED that way on the 2026-11-30 bring-up (quality_mmlu_pro 98 / 100 empty, quality_needle 4 / 4) although the engine answered
correctly. Two rules, both only for a model with the trait:

* **Reserve.** Every JSON request the cells send through the session client gets the model's measured reasoning length added to its output-token limit
  (``max_tokens`` / ``max_completion_tokens`` / ``max_output_tokens`` / ollama ``options.num_predict``). The length is measured at session start (three probe prompts, a
  safety factor, clamped) unless the catalog entry states ``reasoning_reserve_tokens``. A cell that asserts the exact count (a ``length`` cut-off at N tokens) opts out
  with ``max_tokens_exact = true``; the executors whose claim is a token count (``EXACT_KINDS``) never scale.
* **BUDGET.** An answer that is empty, ends by length and carries reasoning is the budget running out, not a wrong answer: the cell is reported INCONCLUSIVE with a
  ``BUDGET`` reason (and ``evidence.budget``) instead of a model FAIL.

Streaming answers get the reserve but are not classified (the executor consumes the stream itself).
"""

from __future__ import annotations

import json
import math
from typing import Any

TRAIT = "reasoning_cannot_disable"
RESERVE_MIN = 256
RESERVE_MAX = 4096
# when the probes cannot be read: the longest reasoning seen on Inkling-2-Mini's bring-up cells
RESERVE_DEFAULT = 1024
SAFETY = 1.5
PROBE_MAX_TOKENS = 1536
PROBES = (
    "Reply with the single word: ok",
    "What is 17 * 23? Answer with the number only.",
    "Which planet is closest to the Sun? A) Venus B) Mercury C) Mars D) Earth. Answer with the letter only.",
)
LIMIT_KEYS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
# executors whose claim IS a token count (logprob per token, decode rate, digest, load shape)
EXACT_KINDS = frozenset(
    {
        "declp",
        "speed",
        "golden",
        "identity",
        "round_profile",
        "soak",
        "memory_ladder",
        "probe",
    }
)
PATHS = (
    "/v1/chat/completions",
    "/v1/messages",
    "/v1/responses",
    "/v1/completions",
    "/api/chat",
    "/api/generate",
)


def has_trait(entry: dict | None) -> bool:
    return TRAIT in set((entry or {}).get("traits", ()))


def clamp(tokens: float) -> int:
    return int(min(RESERVE_MAX, max(RESERVE_MIN, math.ceil(tokens))))


def scale_body(path: str, body: Any, reserve: int) -> tuple[Any, bool]:
    """``body`` with the reserve added to its output-token limit; (body, False) when the path or the body has none."""
    if not isinstance(body, dict) or path.split("?")[0] not in PATHS:
        return body, False
    out = dict(body)
    changed = False
    for k in LIMIT_KEYS:
        if isinstance(out.get(k), int) and not isinstance(out.get(k), bool):
            out[k] += reserve
            changed = True
    opts = out.get("options")
    if (
        isinstance(opts, dict)
        and isinstance(opts.get("num_predict"), int)
        and opts["num_predict"] > 0
    ):
        out["options"] = {**opts, "num_predict": opts["num_predict"] + reserve}
        changed = True
    return out, changed


def _text(v: Any) -> str:
    return v.strip() if isinstance(v, str) else ""


def exhausted(path: str, data: Any) -> bool:
    """True when a complete (non-stream) answer is empty, was cut by the length limit and carries reasoning."""
    if not isinstance(data, dict):
        return False
    if "choices" in data:  # OpenAI chat / completions
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        return (
            ch.get("finish_reason") == "length"
            and not _text(msg.get("content") if "message" in ch else ch.get("text"))
            and bool(_text(msg.get("reasoning_content")) or _text(msg.get("reasoning")))
        )
    if data.get("stop_reason") is not None and "content" in data:  # Anthropic messages
        blocks = [b for b in data.get("content") or [] if isinstance(b, dict)]
        return (
            data.get("stop_reason") == "max_tokens"
            and not any(_text(b.get("text")) for b in blocks if b.get("type") == "text")
            and any(
                _text(b.get("thinking")) for b in blocks if b.get("type") == "thinking"
            )
        )
    if "output" in data:  # OpenAI responses
        items = [i for i in data.get("output") or [] if isinstance(i, dict)]
        said = any(
            _text(c.get("text"))
            for i in items
            if i.get("type") == "message"
            for c in i.get("content") or []
            if isinstance(c, dict)
        )
        thought = any(
            i.get("type") == "reasoning" and (i.get("summary") or i.get("content"))
            for i in items
        )
        return (
            (data.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
            and not said
            and thought
        )
    if "message" in data and "done_reason" in data:  # ollama chat
        m = data.get("message") or {}
        return (
            data.get("done_reason") == "length"
            and not _text(m.get("content"))
            and bool(_text(m.get("thinking")))
        )
    return False


def exhausted_stream(text: str) -> bool:
    """The same judgement for a fully read chat-completions SSE body."""
    content = reasoning = ""
    finish = None
    for line in text.splitlines():
        if not line.startswith("data:") or line.strip() == "data: [DONE]":
            continue
        try:
            ev = json.loads(line[5:])
        except ValueError:
            continue
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            content += d.get("content") or ""
            reasoning += d.get("reasoning_content") or d.get("reasoning") or ""
            finish = ch.get("finish_reason") or finish
    return finish == "length" and not content.strip() and bool(reasoning.strip())


class BudgetClient:
    """The session client of a model that cannot stop reasoning: adds the reserve to output-token limits and records answers that ran out of budget."""

    def __init__(self, inner: Any, reserve: int, notes: dict) -> None:
        self._inner = inner
        self.reserve = reserve
        self._notes = notes
        notes["reasoning_reserve_tokens"] = reserve

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _scaled(self, path: str, kw: dict) -> dict:
        if (
            (self._notes.get("current_cell_params") or {}).get("max_tokens_exact")
            or self._notes.get("current_cell_kind") in EXACT_KINDS
            or "json" not in kw
        ):
            return kw
        body, changed = scale_body(str(path), kw["json"], self.reserve)
        if changed:
            self._notes["budget_scaled"] = self._notes.get("budget_scaled", 0) + 1
        return {**kw, "json": body}

    def _judge(self, path: str, resp: Any) -> None:
        try:
            ctype = resp.headers.get("content-type") or ""
            hit = (
                exhausted_stream(resp.text)
                if "event-stream" in ctype
                else ("json" in ctype and exhausted(str(path), resp.json()))
            )
        except Exception:  # noqa: BLE001  # an unreadable answer is the executor's to judge, never this classifier's
            return
        if hit:
            self._notes.setdefault("budget_hits", []).append(
                {"cell": self._notes.get("current_cell"), "path": str(path)}
            )

    def post(self, url: Any, **kw: Any) -> Any:
        resp = self._inner.post(url, **self._scaled(url, kw))
        self._judge(url, resp)
        return resp

    def request(self, method: str, url: Any, **kw: Any) -> Any:
        resp = self._inner.request(method, url, **self._scaled(url, kw))
        self._judge(url, resp)
        return resp

    def stream(self, method: str, url: Any, **kw: Any) -> Any:
        return self._inner.stream(method, url, **self._scaled(url, kw))


def calibrate(
    client: Any, model_id: str, entry: dict | None = None
) -> tuple[int, list[int]]:
    """(reserve, measured): the catalog's ``reasoning_reserve_tokens`` when stated, else SAFETY x the longest completion of the probes, clamped."""
    stated = (entry or {}).get("reasoning_reserve_tokens")
    if isinstance(stated, int) and stated > 0:
        return clamp(stated), []
    measured: list[int] = []
    for prompt in PROBES:
        try:
            r = client.post(
                "/v1/chat/completions",
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": PROBE_MAX_TOKENS,
                    "temperature": 0,
                },
            )
            n = (r.json().get("usage") or {}).get("completion_tokens")
        except Exception:  # noqa: BLE001
            continue
        if isinstance(n, int) and n > 0:
            measured.append(n)
    return (clamp(SAFETY * max(measured)) if measured else RESERVE_DEFAULT), measured


def wrap(client: Any, entry: dict | None, model_id: str, notes: dict) -> Any:
    """``client`` itself for an ordinary model; a BudgetClient (reserve measured now) for one with the trait."""
    if not has_trait(entry):
        return client
    reserve, measured = calibrate(client, model_id, entry)
    notes["reasoning_probe_tokens"] = measured
    return BudgetClient(client, reserve, notes)


def judge(notes: dict, out: Any, outcome_cls: Any) -> Any:
    """A FAIL of a cell whose answers ran out of budget becomes INCONCLUSIVE with a BUDGET reason; any other outcome is returned as it is."""
    hits = [
        h
        for h in notes.pop("budget_hits", [])
        if h.get("cell") == notes.get("current_cell")
    ]
    if out.status != "FAIL" or not hits:
        return out
    paths = sorted({h["path"] for h in hits})
    reserve = notes.get("reasoning_reserve_tokens")
    return outcome_cls(
        "INCONCLUSIVE",
        [
            f"BUDGET: {len(hits)} answer(s) on {', '.join(paths)} ended by length with only reasoning (reserve {reserve} tokens added): the token budget, not the model, is what failed",
            *out.reasons,
        ],
        out.metrics,
        {**out.evidence, "budget": True, "budget_hits": len(hits)},
    )
