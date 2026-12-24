"""What the short suite of the quality gate asks, and of which servers. ``sha`` is the fingerprint of its captures: this file's source, the conversations and
``qplan.py``. Whatever changes a capture belongs here (texts, groups, settings, drafts, when a client leaves); how captures are judged is ``qshort.py``.

96 conversations of three turns (``scripts/data/quality_short.jsonl``, about 80 to 3,800 tokens). Two servers per arm (a third one, with a cache that is too small, is ``qbusy``):

* ``G`` (no prefix cache): every prompt cold (group ``shortcold``), then once more with drafts that hold one wrong token (``shortreject``): the server verifies the
  window, keeps the rows before the wrong token and takes back the rest. Every token after a rejection is scored, against the reference and against the same
  arm's decode without drafts. Every second conversation decodes its three turns at once, so rows that keep different lengths share a step.
* ``H`` (prefix cache as in production, replies stored for the next turn): turn 1, turn 1 again, turn 2, turn 2 again, turn 3, turn 3 again. A first request
  for turn 2 or 3 restores the conversation so far (``shortturn``), a repeated one the last checkpoint of its own prompt (``shortagain``). The server chooses the
  cuts; nothing here names one.
Everything lies in directories of its own: adding or changing this suite never touches a capture of the main plan."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import qplan

HOOKS = 1  # raise it when ``qhooks.py`` or ``qrun.py`` record or ask the short groups in another way
CORPUS_FILE = Path(__file__).resolve().parents[1] / "data" / "quality_short.jsonl"
GROUPS = {
    "G": ("shortcold", "shortreject"),
    "H": ("shortturn", "shortagain"),
}
RECORDED = {  # request group -> the paths of its prefill and of its decode records
    "shortcold": ("short_cold", "short_cold_decode"),
    "shortturn": ("short_turn", "short_turn_decode"),
    "shortagain": ("short_restore", "short_restore_decode"),
    "shortreject": ("short_reject_decode",),
}
CONVERSATIONS = 96  # half with tools, half chat
STEPS = 16  # forced decode steps behind each prompt (fewer when the reply is shorter)
MIN_REJECTED = 200  # verify windows with a rejected token an arm must have run
MIN_CACHED = 32  # a warm request that restored less did not test a restore
MIN_WARM_SHARE = 0.9
END = "<|im_end|>"
TEACHERS = 2  # jobs the fp32 teacher of these windows is split into

_COLD = {
    "YUNSHU_DRAFT": "off",
    "YUNSHU_APC_DISK": "0",
    "YUNSHU_APC_MEMORY_GB": "0",
    "YUNSHU_NEXT_TURN_PREFILL": "off",
    "YUNSHU_CONSOLE": "0",
    "YUNSHU_AUTH_DISABLED": "1",
}
_WARM = {k: v for k, v in _COLD.items() if k != "YUNSHU_NEXT_TURN_PREFILL"} | {
    "YUNSHU_APC_MEMORY_GB": "8"
}
SETTINGS = {
    "G": _COLD,
    "H": _WARM,  # the prefix cache as production runs it: replies are stored for the next turn
}


def corpus() -> tuple[list[dict], str]:
    raw = CORPUS_FILE.read_bytes()
    return [json.loads(x) for x in raw.decode().splitlines() if x.strip()], sha()


def sha() -> str:
    h = hashlib.sha256(CORPUS_FILE.read_bytes())
    for f in (Path(__file__), Path(qplan.__file__)):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def wrong_draft(forced: list[int], at: int, k: int, turn: int) -> tuple[list[int], int]:
    """A draft of ``k`` tokens after ``forced[at]`` with one wrong token, and how many window rows the target keeps. The place of the wrong token goes round
    (the first one included), and what follows it is the true text again: a row that keeps too much, or the state of a rejected token, is then wrong
    in every later position."""
    out = forced[at + 1 : at + 1 + k]
    j = turn % k
    true = out[j]
    out[j] = next((t for t in forced if t != true), true + 1)
    return out, j + 1


def prompts(tok, conv: dict) -> list[qplan.Req]:
    """The request of every turn: the conversation up to where the server would answer, and the reply's first tokens as the forced continuation (never the
    end-of-turn token: a forced stop token would end the row)."""
    ids = qplan.canonical(tok, conv["text"])
    out = []
    for letter, at in zip("abc", conv["turns"], strict=False):
        cut = len(qplan.canonical(tok, conv["text"][:at]))
        stop = len(qplan.canonical(tok, conv["text"][: conv["text"].index(END, at)]))
        if (
            ids[:cut] != qplan.canonical(tok, conv["text"][:at])
            or ids[:stop] != ids[:cut] + ids[cut:stop]
        ):
            raise RuntimeError(
                f"{conv['id']}: turn {letter} does not tokenize as a prefix"
            )
        forced = ids[cut : min(stop, cut + STEPS + 1)]
        out.append(
            qplan.Req(
                f"{conv['id']}@{letter}",
                conv["text"][:at],
                cut,
                ids[:cut],
                forced,
                ids[max(0, cut - qplan.TAIL) : cut],
                len(forced),
                record_prefill=True,
            )
        )
    return out


def build(tok, rows: list[dict], server: str) -> list[qplan.Group]:
    out: list[qplan.Group] = []
    rejected: list[qplan.Group] = []
    for c, conv in enumerate(rows):
        rejects: list[qplan.Req] = []
        for i, req in enumerate(prompts(tok, conv)):
            if server == "G":
                out.append(qplan.Group("shortcold", [req]))
                rejects.append(
                    qplan.Req(
                        **{
                            **req.__dict__,
                            "record_prefill": False,
                            "spec_widths": list(qplan.SPEC_WIDTHS),
                        }
                    )
                )
                continue
            # turn 1 is cold here too: it only fills the cache (its reply is still forced, so that the stored reply is the conversation's)
            seed = i == 0
            first = qplan.Req(
                **{**req.__dict__, "seed": seed, "record_prefill": not seed}
            )
            out.append(qplan.Group("shortturn", [first]))
            out.append(qplan.Group("shortagain", [req]))
        if server == "G" and c // 2 % 2:  # every second one of each kind
            rejected.append(qplan.Group("shortreject", rejects, concurrent=True))
        elif server == "G":
            rejected += [qplan.Group("shortreject", [r]) for r in rejects]
    return out + rejected


def warm_check(results: dict[str, dict]) -> None:
    """Fail closed: the warm server's requests must have restored something. A very short first prompt may not."""
    got = [r["cached"] >= MIN_CACHED for r in results.values()]
    if not got or np.mean(got) < MIN_WARM_SHARE:
        raise RuntimeError(
            f"short: only {sum(got)} of {len(got)} repeated or continued prompts restored {MIN_CACHED} tokens"
        )


def reject_check(engaged: dict) -> None:
    """Fail closed: windows with a rejected token must have been verified and taken back."""
    got = engaged.get("rejected_windows", 0)
    if got < MIN_REJECTED:
        raise RuntimeError(f"short: only {got} verify windows rejected a draft token")
