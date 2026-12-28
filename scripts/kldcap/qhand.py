"""The handover cell of the quality gate: checkpoints that two owners hold at once.

SPEC-67 let a request take a prefix out of a disk write that was not finished, and let the next turn take over the last turn's checkpoint in place. Both shared mutable
state between owners, and every verdict was a PASS, because no scored request ever took either way: a short checkpoint is written in 0.15 s and stays in memory.
Here the prefixes are long, a disk write starts 2 s late (``SLOW_WRITE``), and the next request follows at once.

Server ``J`` runs four phases, each a server of its own, over the two long windows of the main corpus (17K and 65K tokens), whose teacher records exist:

* ``cold``: no cache, each window in one prefill (``hand_cold``). The arm's own yardstick.
* ``serve``: 0.1 GiB of cache, so a long checkpoint lives only in its disk write. A prompt, then two longer ones at once that start with it (``hand_serve``).
* ``adopt``: 8 GiB. A turn, then at once the next one, which takes over its checkpoint while it is still being written (``hand_adopt_prefill``, ``hand_adopt``). Then the
  server is killed, so the files are those of the first turns.
* ``disk``: the same home again. What was written during the handover is restored and continued (``hand_disk_prefill``, ``hand_disk``). A restored prefix is not computed, so a disk request
  scores exactly what the restore left of its prompt (``qhooks.prefill_segment`` scores ``[restored, prompt end)``): the prompt has to outlast the longest checkpoint of the phase before it
  (``AFTER``), or the two arms score different amounts of the same text and one of them scores a handful.

How it is judged is ``qhandover.py``, which can change without new captures. ``entered`` fails the capture when a way the arm's code has was not taken (its engagement counter is 0),
except the takeover in place where no request could take it: a checkpoint is taken over only when its buffers have room for the whole next prompt, and a model whose
rows are copied into the decode batch (the packed Qwen3.5 layer) stores it with the room of its own prompt. The hooks count these (``TOO_SMALL``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from . import qplan

HOOKS = 1  # legacy marker; qidentity now fingerprints the capture dependencies
SERVER = "J"
GROUPS = ("handcold", "handseed", "handserve", "handadopt", "handdisk")
RECORDED = {  # request group -> the paths of its records
    "handcold": ("hand_cold",),
    "handseed": ("hand_seed",),
    "handserve": ("hand_serve",),
    "handadopt": ("hand_adopt_prefill", "hand_adopt"),
    "handdisk": ("hand_disk_prefill", "hand_disk"),
}
PATHS = (
    "hand_serve",
    "hand_adopt_prefill",
    "hand_adopt",
    "hand_disk_prefill",
    "hand_disk",
)
WAYS = {
    "apc_lookup_served_inflight": "handserve",
    "apc_lookup_adopted": "handadopt",
}  # counter -> the group it must move in
TOO_SMALL = "quality_adoption_too_small"  # counted by the hooks: the checkpoint was there, its buffers were shorter than the prompt
NO_ENTRY = "quality_adoption_no_entry"  # the lookup found no checkpoint of that length to take over
FRESH_TIP = "quality_adoption_fresh_tip"  # the checkpoint is the conversation's own fresh tip, so the row is meant to get a copy
ATTEMPTED = "quality_adoption_attempted"  # every lookup that asked for a takeover and took nothing, whatever the reason
REFUSED = (
    TOO_SMALL,
    NO_ENTRY,
    FRESH_TIP,
)  # the reasons the engine declines with and no trace of its own
CUTS = (0.55, 0.88)  # where the shared prefixes end, as shares of a window
REPLY = 4  # forced tokens of a first turn: the next request must come while its checkpoint is being written
SLOW_WRITE = 2.0  # seconds a disk write waits before it starts, in the hooks: as behind a busy disk. A short prompt is written in 0.15 s
STEPS = 384  # forced tokens of a scored request: four of them pass the 1,500 tokens a mean needs
SIBLINGS = (300, 700)  # tokens the two concurrent prompts add to the shared prefix
NEXT_TURN = 400  # tokens the next turn adds to the last reply
DISK_NEW = 512  # tokens of the disk prompt no checkpoint of the phase before it can hold, so what a disk request scores whatever it restores
AFTER = (
    REPLY + NEXT_TURN + STEPS + DISK_NEW
)  # the adopt phase's own prompt (cut + REPLY + NEXT_TURN), the reply it generates (STEPS), then DISK_NEW more
MIN_SHARE = 0.9  # of the prefix that must have come from the cache
_COMMON = {
    "YUNSHU_DRAFT": "off",
    "YUNSHU_NEXT_TURN_PREFILL": "off",
    "YUNSHU_CONSOLE": "0",
    "YUNSHU_AUTH_DISABLED": "1",
    "YUNSHU_APC_REFERENCE_MIN_GB": "0.05",
}
_OFF = {**_COMMON, "YUNSHU_APC_MEMORY_GB": "0", "YUNSHU_APC_DISK": "0"}
_SMALL = {**_COMMON, "YUNSHU_APC_MEMORY_GB": "0.1", "YUNSHU_APC_DISK": "1"}
_LARGE = {**_COMMON, "YUNSHU_APC_MEMORY_GB": "8", "YUNSHU_APC_DISK": "1"}


@dataclass
class Phase:
    settings: dict[str, str]
    groups: list[qplan.Group]
    fresh: bool = True  # an empty home
    settle: float = (
        0.0  # seconds after the last request, for writes that must be complete
    )
    graceful: bool = False
    name: str = field(default="")


def sha(*, teacher: bool = False) -> str:
    from . import qidentity

    return qidentity.sha("hand", teacher=teacher)


def beside(arm: Path) -> Path:
    """The directory of this server's captures of an arm."""
    from . import qidentity

    arm = qidentity.stem(arm)
    return arm.with_name(f"{arm.name}.hand-{sha()}")


# ---- what is asked -----------------------------------------------------------------------------------------------------------------


def _req(tok, ids: list[int], wid: str, end: int, steps: int, **kw) -> qplan.Req:
    cut = qplan.stable_cut(tok, ids, end)
    forced = ids[cut : cut + steps + 1]
    return qplan.Req(
        wid,
        tok.decode(ids[:cut]),
        cut,
        ids[:cut],
        forced,
        ids[cut - qplan.TAIL : cut],
        len(forced),
        **kw,
    )


def phases(tok, rows: list[dict]) -> list[Phase]:
    cold, serve, adopt, disk = [], [], [], []
    for w in (r for r in rows if r["group"] == "long"):
        ids = qplan.canonical(tok, w["text"])
        cold.append(
            qplan.Group(
                "handcold",
                [
                    qplan.Req(
                        w["id"],
                        w["text"],
                        len(ids),
                        ids,
                        [],
                        ids[-qplan.TAIL :],
                        1,
                        record_prefill=True,
                    )
                ],
            )
        )
        for k, share in enumerate(CUTS):
            at = int(len(ids) * share)
            seed = _req(tok, ids, f"{w['id']}@s{k}", at, REPLY)
            cut = seed.prompt_len
            serve.append(qplan.Group("handseed", [seed]))
            pair = [
                _req(tok, ids, f"{w['id']}@b{k}{i}", cut + more, STEPS)
                for i, more in enumerate(SIBLINGS)
            ]
            serve.append(qplan.Group("handserve", pair, concurrent=True))
            adopt.append(
                qplan.Group("handseed", [_req(tok, ids, f"{w['id']}@t{k}", at, REPLY)])
            )
            adopt.append(
                qplan.Group(
                    "handadopt",
                    [
                        _req(
                            tok,
                            ids,
                            f"{w['id']}@n{k}",
                            cut + REPLY + NEXT_TURN,
                            STEPS,
                            record_prefill=True,
                        )
                    ],
                )
            )
            if cut + AFTER + STEPS + 1 > len(ids):
                raise RuntimeError(
                    f"handover: the disk prompt of {w['id']}@d{k} ends at {cut + AFTER} of "
                    f"{len(ids)} tokens and leaves {len(ids) - cut - AFTER} for the {STEPS} it "
                    f"must generate: DISK_NEW does not fit this window"
                )
            disk.append(
                qplan.Group(
                    "handdisk",
                    [
                        _req(
                            tok,
                            ids,
                            f"{w['id']}@d{k}",
                            cut + AFTER,
                            STEPS,
                            record_prefill=True,
                        )
                    ],
                )
            )
    return [
        Phase(_OFF, cold, name="cold"),
        Phase(_SMALL, serve, name="serve"),
        Phase(_LARGE, adopt, settle=30.0, name="adopt"),
        Phase(_LARGE, disk, fresh=False, name="disk"),
    ]


def shared(req: qplan.Req) -> int:
    """How many tokens of a request's prompt an earlier one had computed."""
    part = req.wid.split("@", 1)[1]
    more = {
        "b": lambda: SIBLINGS[int(part[2])],
        "n": lambda: REPLY + NEXT_TURN,
        "d": lambda: AFTER,
    }[part[0]]()
    return req.prompt_len - more


def adopted(ran: dict) -> int:
    """How many requests of the cell took a checkpoint over in place."""
    counters = (ran.get("handadopt") or {}).get("counters", {})
    return int(counters.get("apc_lookup_adopted") or 0)


def refusals(ran: dict) -> tuple[int, int]:
    """``(attempts, explained)`` over the handadopt group, both counted by the same hook in the same run: how many lookups asked for a takeover and took nothing, and how many of those
    the tool can name a reason for. The two are the same unit, which the old comparison was not: it set the number of ``handadopt`` cells of ``_cells.json`` (merged over the phases of a
    restarted server) against a count of decline events, so 12-27 measured 4 cells and 2 declines and neither could say which request was which."""
    c = (ran.get("handadopt") or {}).get("counters", {})
    return int(c.get(ATTEMPTED) or 0), sum(int(c.get(r) or 0) for r in REFUSED)


def entered(tree: Path, ran: dict, cells: dict) -> str:
    """Fail closed: every way this tree has was taken by the requests made for it, and the prefixes came from the cache. Returns what to say when no request could
    take the takeover in place and every refusal of it has a reason the tool named, else nothing."""
    source = (Path(tree) / "python" / "yunshu_engine" / "apc_manager.py").read_text()
    missed = [
        f"{counter} in {group}"
        for counter, group in WAYS.items()
        if f'"{counter}"' in source
        and not (ran.get(group) or {}).get("counters", {}).get(counter)
    ]
    c = (ran.get("handadopt") or {}).get("counters", {})
    attempts, explained = refusals(ran)
    small, tip = int(c.get(TOO_SMALL) or 0), int(c.get(FRESH_TIP) or 0)
    unreachable = ""
    # every refusal named, and at least one of them found its checkpoint: that is what proves the checkpoints exist, so a way that never found
    # one stays a failure instead of passing as unreachable (a decline with no reason at all -- the engine's own queue, a replaced entry -- is not named either)
    if (
        attempts
        and attempts == explained
        and small + tip
        and "apc_lookup_adopted in handadopt" in missed
    ):
        missed.remove("apc_lookup_adopted in handadopt")
        unreachable = (
            f"no takeover in place can happen here: all {attempts} lookups of the cell took nothing, and each has a reason "
            f"({small} found the checkpoint with less room than the next prompt needs, {tip} was the conversation's fresh "
            f"tip, {explained - small - tip} found no checkpoint of that length)"
        )
    if missed:
        raise RuntimeError(
            f"handover: the code has these ways and no request took them: {', '.join(missed)}"
        )
    for group in ("handserve", "handadopt", "handdisk"):
        got = [c for c in cells.values() if c.get("kind") == group]
        full = [c["cached"] >= MIN_SHARE * c["shared"] for c in got]
        if not full or sum(full) < len(full) / 2:
            raise RuntimeError(
                f"handover: only {sum(full)} of {len(full)} requests of {group} got their prefix from the cache"
            )
    return unreachable
