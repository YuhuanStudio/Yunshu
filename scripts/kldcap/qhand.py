"""The handover cell of the quality gate: checkpoints that two owners hold at once.

SPEC-67 let a request take a prefix out of a disk write that was not finished, and let the next turn take over the last turn's checkpoint in place. Both shared mutable
state between owners, and every verdict was a PASS, because no scored request ever took either way: a short checkpoint is written in 0.15 s and stays in memory.
Here the prefixes are long and the next request follows at once.

Server ``J`` runs four phases, each a server of its own, over the two long windows of the main corpus (17K and 65K tokens), whose teacher records exist:

* ``cold``: no cache, each window in one prefill (``hand_cold``). The arm's own yardstick.
* ``serve``: 0.25 GiB of cache, so a long checkpoint lives only in its disk write. A prompt, then two longer ones at once that start with it (``hand_serve``).
* ``adopt``: 8 GiB. A turn, then at once the next one, which takes over its checkpoint while it is still being written (``hand_adopt_prefill``, ``hand_adopt``). Then the
  server is killed, so the files are those of the first turns.
* ``disk``: the same home again. What was written during the handover is restored and continued (``hand_disk_prefill``, ``hand_disk``).

``entered`` fails the capture when a way the arm's code has was not taken (its engagement counter is 0)."""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass, field
from pathlib import Path

from . import qjudge, qplan, qrule, qstats

HOOKS = 1  # raise it when ``qhooks.py`` or ``qrun.py`` ask or count for this server in another way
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
CUTS = (0.55, 0.88)  # where the shared prefixes end, as shares of a window
REPLY = 64  # forced tokens of a first turn
STEPS = 352  # forced tokens of a scored request
SIBLINGS = (300, 700)  # tokens the two concurrent prompts add to the shared prefix
NEXT_TURN = 400  # tokens the next turn adds to the last reply
AFTER = 200  # tokens a prompt adds to a restored file
MIN_SHARE = 0.9  # of the prefix that must have come from the cache
_COMMON = {
    "YUNSHU_DRAFT": "off",
    "YUNSHU_NEXT_TURN_PREFILL": "off",
    "YUNSHU_CONSOLE": "0",
    "YUNSHU_AUTH_DISABLED": "1",
    "YUNSHU_APC_REFERENCE_MIN_GB": "0.05",
}
_OFF = {**_COMMON, "YUNSHU_APC_MEMORY_GB": "0", "YUNSHU_APC_DISK": "0"}
_SMALL = {**_COMMON, "YUNSHU_APC_MEMORY_GB": "0.25", "YUNSHU_APC_DISK": "1"}
_LARGE = {**_COMMON, "YUNSHU_APC_MEMORY_GB": "8", "YUNSHU_APC_DISK": "1"}
SE_SCALE = {
    "hand_serve": 1.6
}  # concurrent rows, as ``qrule.SE_SCALE`` has it for ``rows``
MARGIN = {"prefill": (0.10, 0.010), "decode": (0.25, 0.020)}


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


def sha() -> str:
    h = hashlib.sha256(Path(__file__).read_bytes())
    h.update(qplan.CORPUS_FILE.read_bytes())
    for f in (qplan.canonical, qplan.stable_cut):
        h.update(inspect.getsource(f).encode())
    return h.hexdigest()[:12]


def beside(arm: Path) -> Path:
    """The directory of this server's captures of an arm."""
    return arm.with_name(f"{arm.name.removesuffix('.ran')}.hand-{sha()}")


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
        Phase(_LARGE, adopt, settle=5.0, name="adopt"),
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


def entered(tree: Path, ran: dict, cells: dict) -> None:
    """Fail closed: every way this tree has was taken by the requests made for it, and the prefixes came from the cache."""
    source = (Path(tree) / "python" / "yunshu_engine" / "apc_manager.py").read_text()
    missed = [
        f"{counter} in {group}"
        for counter, group in WAYS.items()
        if f'"{counter}"' in source
        and not (ran.get(group) or {}).get("counters", {}).get(counter)
    ]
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


# ---- judging -----------------------------------------------------------------------------------------------------------------------


def _within(cmp: dict, path: str) -> qrule.Judged:
    scale = SE_SCALE.get(path, 1.0)
    for x in cmp["cells"].values():
        x["se"] = max(x["se"] * scale, qstats.SE_FLOOR)
        x["t"] = x["diff"] / x["se"]
    if cmp["cells"]:
        cmp["tmax"] = max(x["t"] for x in cmp["cells"].values())
    return qrule.judge(
        cmp,
        "handover",
        margin=MARGIN["prefill" if path.endswith("prefill") else "decode"],
    )


def against(
    ref, base: Path, cand: Path, boot: int = qstats.BOOT
) -> dict[str, tuple[dict, qrule.Judged]]:
    """The candidate against the base; both arguments are ``beside`` directories."""
    out = {}
    for path in PATHS:
        x, y = (
            qjudge.scores(ref, qjudge.load_path(d, "id", path)) for d in (base, cand)
        )
        cmp = qjudge.compare_scores(x, y, boot=boot)
        out[path] = (cmp, _within(cmp, path))
    return out


def alone(
    ref, arm: Path, boot: int = qstats.BOOT
) -> dict[str, tuple[dict, qrule.Judged]]:
    """One arm against itself: the tokens behind a handover against the same tokens in one cold prefill."""
    cold = qjudge.load_path(arm, "id", "hand_cold")
    out = {}
    for path in PATHS:
        recs = qjudge.load_path(arm, "id", path)
        same = {}
        for wid, rec in recs.items():
            whole = cold[qplan.ref_wid(wid)]
            at = rec["pos"] - whole["pos"][0]
            same[wid] = {k: v[at] for k, v in whole.items()}
        x, y = qjudge.scores(ref, same), qjudge.scores(ref, recs)
        cmp = qjudge.compare_scores(*qjudge.common(x, y), boot=boot)
        out[f"{path}:cold"] = (cmp, _within(cmp, path))
    return out
