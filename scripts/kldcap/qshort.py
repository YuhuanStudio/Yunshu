"""The short conversations of the quality gate: does a restored prompt answer like the same prompt computed in one span?

The other cache paths restore 832 tokens or more of plain text and then compute about 1,000 more. An everyday turn is the opposite: a system prompt or a
tool list, one more message, and 1 to 300 tokens computed behind the cut. B-522 lived there: a prompt computed in two spans gave another first token than in one
span, in every version, and every verdict was a PASS, because a verdict compares two versions and both had it.

So these paths are judged twice:

* candidate against base, like every path (``short_cold``, ``short_restore``, ``short_turn``, ``short_decode``);
* each arm against ITSELF: what the server computed behind a cut against what it computed in one span, both against the fp32 reference
  (``consistency``). A standing defect shows here, whatever the base does.

48 conversations of three turns (``scripts/data/quality_short.jsonl``, about 80 to 3,800 tokens). Three servers per arm:

* ``G`` (no prefix cache): every prompt cold (group ``shortcold``), then once more with drafts that hold one wrong token (``shortreject``): the server verifies the
  window, keeps the rows before the wrong token and takes back the rest. Every token after a rejection is scored, against the reference and against the same
  arm's decode without drafts. Every second conversation decodes its three turns at once, so rows that keep different lengths share a step.
* ``H`` (prefix cache as in production, replies stored for the next turn): turn 1, turn 1 again, turn 2, turn 2 again, turn 3, turn 3 again. A first request
  for turn 2 or 3 restores the conversation so far (``shortturn``), a repeated one the last checkpoint of its own prompt (``shortagain``). The server chooses the
  cuts; nothing here names one.
* ``I`` (prefix cache with room for a few checkpoints only): the three turns of a conversation at once, so they share prefixes that are still being computed, beside
  a request that continues the conversation and is given up by its client (``shortbusy``); then the same again (``shortafter``), from checkpoints that a
  cancelled row, an eviction and rows of the same batch have had their hands on. A cache object two owners write to shows here (SPEC-67 passed 13 of 13 paths).

Everything lies in directories of its own: adding or changing this suite never touches a capture of the main plan."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import metrics, qjudge, qplan, qrule, qstats

CORPUS_FILE = Path(__file__).resolve().parents[1] / "data" / "quality_short.jsonl"
GROUPS = {
    "G": ("shortcold", "shortreject"),
    "H": ("shortturn", "shortagain"),
    "I": ("shortbusy", "shortafter"),
}
PATHS = (
    "short_cold",
    "short_restore",
    "short_turn",
    "short_decode",
    "short_reject",
    "short_busy",
)
WARM = ("short_restore", "short_turn")
RECORDED = {  # request group -> the paths of its prefill and of its decode records
    "shortcold": ("short_cold", "short_cold_decode"),
    "shortturn": ("short_turn", "short_turn_decode"),
    "shortagain": ("short_restore", "short_restore_decode"),
    "shortreject": ("short_reject_decode",),
    "shortbusy": ("short_busy_decode",),
    "shortafter": ("short_after_decode",),
}
# the busy server's client: how it gives up a request that continues the conversation. After its first tokens, or while its prompt is computed
CUT = {"shortbusy": "tokens", "shortafter": "prompt"}
MIN_CUT, MIN_EVICTED = 24, 24
CONVERSATIONS = 48  # half with tools, half chat
STEPS = 16  # forced decode steps behind each prompt (fewer when the reply is shorter)
MIN_REJECTED = 200  # verify windows with a rejected token an arm must have run
MIN_CACHED = 32  # a warm request that restored less did not test a restore
MIN_WARM_SHARE = 0.9
END = "<|im_end|>"
REF_SHARDS = 2
# what the 95 % limit of a restore's own loss must stay under: over the tokens behind the cut, and on the first token of the answer
MARGIN_SPAN = (0.25, 0.020)
MARGIN_ANSWER = (0.50, 0.050)


def corpus() -> tuple[list[dict], str]:
    raw = CORPUS_FILE.read_bytes()
    return [json.loads(x) for x in raw.decode().splitlines() if x.strip()], sha()


def sha() -> str:
    """The suite's fingerprint: its conversations and how they are asked."""
    h = hashlib.sha256(CORPUS_FILE.read_bytes())
    h.update(json.dumps([GROUPS, RECORDED, STEPS, REF_SHARDS], sort_keys=True).encode())
    return h.hexdigest()[:12]


# ---- what is asked -----------------------------------------------------------------------------------------------------------------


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
        if server == "I":
            reqs = [
                qplan.Req(**{**r.__dict__, "record_prefill": False})
                for r in prompts(tok, conv)
            ]
            out += [qplan.Group(g, reqs, concurrent=True) for g in GROUPS["I"]]
            continue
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
        if server == "G" and c % 2:
            rejected.append(qplan.Group("shortreject", rejects, concurrent=True))
        elif server == "G":
            rejected += [qplan.Group("shortreject", [r]) for r in rejects]
    return out + rejected


def reference(tok, rows: list[dict]) -> list[qplan.Group]:
    return qplan.reference_group(tok, rows)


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


def given_up(group: qplan.Group) -> tuple[str, str] | None:
    """The request a client gives up beside ``group``: its text (longer than every scored prompt, so it matches none) and when."""
    when = CUT.get(group.name)
    return (group.reqs[-1].text + "Let me think about", when) if when else None


def busy_check(engaged: dict, cells: dict) -> None:
    """Fail closed: clients gave up, checkpoints were evicted, and the second round still restored something."""
    cut, evicted = engaged.get("given_up", 0), engaged.get("ram_evictions", 0)
    seen = (engaged.get("yunshu_counters") or {}).get("cancel", 0)
    if cut < MIN_CUT or seen < MIN_CUT // 2 or evicted < MIN_EVICTED:
        raise RuntimeError(
            f"short: {cut} requests given up ({seen} seen by the engine) and {evicted} checkpoints evicted on the busy server"
        )
    again = [c["cached"] >= MIN_CACHED for k, c in cells.items() if k.endswith(":shortafter")]  # fmt: skip
    if not again or np.mean(again) < 0.5:
        raise RuntimeError(
            f"short: only {sum(again)} of {len(again)} prompts restored anything on the busy server"
        )


# ---- judging -----------------------------------------------------------------------------------------------------------------------


def records(arm: Path, path: str) -> dict[str, dict]:
    if path == "short_reject":
        return qjudge.load_path(arm, "id", "short_reject_decode")
    if path == "short_busy":
        return {
            f"{wid}{group}": rec
            for group in GROUPS["I"]
            for wid, rec in qjudge.load_path(arm, "id", RECORDED[group][0]).items()
        }
    if path != "short_decode":
        return qjudge.load_path(arm, "id", path)
    out = {}
    for _, decode in (r for r in RECORDED.values() if len(r) == 2):
        for wid, rec in qjudge.load_path(arm, "id", decode).items():
            # one conversation decoded cold, continued and repeated: three records of the same positions
            out[f"{wid}{decode}"] = rec
    return out


def pair(ref, a: dict[str, dict], b: dict[str, dict]):
    """The scores of two arms' records over the positions both hold."""
    shared = set(a) & set(b)
    if not shared:
        return None
    x, y = (qjudge.scores(ref, {w: r[w] for w in shared}) for r in (a, b))
    x, y = qjudge.common(x, y)
    for s in (
        x,
        y,
    ):  # the bootstrap resamples conversations: their turns and paths share text
        assert s.text is not None
        s.block = s.text // qjudge.TEXT_STRIDE
    return x, y


def answers(ref, cold: dict[str, dict], warm: dict[str, dict], boot: int) -> dict:
    """The first token of every answer: the distribution at the prompt's last position, warm against cold. Clusters are conversations. Also the plain
    distance between the two (``between``), which needs no reference."""
    rows = []
    for wid in sorted(set(cold) & set(warm)):
        r = ref[qplan.ref_wid(wid)]
        a, b = (_last(x[wid]) for x in (cold, warm))
        if a[0] != b[0]:
            raise qjudge.RecordError(f"{wid}: the two runs end at different positions")
        at = np.array([a[0]])
        truth = metrics.Window(r.ids[at], r.lp[at], r.next_lp[at], r.tokens[at])
        rows.append(
            (
                qplan.ref_wid(wid),
                metrics.kld_per_position(truth, a[1])[0],
                metrics.kld_per_position(truth, b[1])[0],
                metrics.kld_per_position(a[1], b[1])[0],
                r.ids[at[0], 0] == a[1].ids[0, 0],
                r.ids[at[0], 0] == b[1].ids[0, 0],
            )
        )
    if not rows:
        raise qjudge.RecordError("no prompt was computed both ways")
    names, inverse = np.unique([r[0] for r in rows], return_inverse=True)
    v = np.array([r[1:] for r in rows], dtype=np.float64)
    diff = np.stack([v[:, 1] - v[:, 0], v[:, 3] - v[:, 4]], axis=1)
    sums = np.stack([np.bincount(inverse, diff[:, j]) for j in range(2)])
    count = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(20261223)
    pick = rng.integers(0, len(names), size=(max(boot, 200), len(names)))
    reps = sums[:, pick].sum(axis=2) / count[pick].sum(axis=1)
    cells = {}
    for j, name in enumerate(("kld", "top1")):
        d, se = (
            float(diff[:, j].mean()),
            max(float(reps[j].std(ddof=1)), qstats.SE_FLOOR),
        )
        cells[name] = dict(diff=d, se=se, t=d / se, n=len(rows))
    return few_texts(
        dict(
            identical=bool((v[:, 2] == 0).all()),
            cells=cells,
            tmax=0.0,
            tokens=len(rows),
            base=dict(kld=float(v[:, 0].mean()), top1=float(v[:, 3].mean())),
            cand=dict(kld=float(v[:, 1].mean()), top1=float(v[:, 4].mean())),
            between=dict(
                median=float(np.median(v[:, 2])),
                mean=float(v[:, 2].mean()),
                max=float(v[:, 2].max()),
            ),
        )
    )


def _last(rec: dict):
    i = int(np.argmax(rec["pos"]))
    at = slice(i, i + 1)
    return int(rec["pos"][i]), metrics.Window(
        rec["ids"][at], rec["lp"][at], rec["next_lp"][at], rec["tokens"][at]
    )


def few_texts(cmp: dict) -> dict:
    """The rule's threshold is a normal one; an error estimated from 48 conversations (24 of one kind) has Student's tails. Widening the error by the ratio of
    the two quantiles keeps the false-FAIL rate of the other paths, and it makes the margin harder to meet, not easier."""
    for name, x in cmp["cells"].items():
        x["se"] *= widen(CONVERSATIONS // (2 if "[" in name else 1) - 1)
        x["t"] = x["diff"] / x["se"]
    if cmp["cells"]:
        cmp["tmax"] = max(x["t"] for x in cmp["cells"].values())
    return cmp


def widen(df: int, z: float = qrule.C) -> float:
    """Student's quantile over the normal one at the tail probability of ``z`` (Cornish-Fisher, two terms)."""
    return 1 + (z**2 + 1) / (4 * df) + (5 * z**4 + 16 * z**2 + 3) / (96 * df**2)


def within(cmp: dict, margin: tuple[float, float]) -> qrule.Judged:
    """The gate's rule with this suite's own margins."""
    return qrule.judge(cmp, "short", margin=margin)


def consistency(
    ref, arm: Path, boot: int = qstats.BOOT
) -> dict[str, tuple[dict, qrule.Judged]]:
    """One arm against itself: ``<path>:span`` over all tokens computed behind the cut, ``<path>:answer`` on the first token of the answer."""
    cold = records(arm, "short_cold")
    out = {}
    for path in WARM:
        warm = records(arm, path)
        both = pair(ref, cold, warm)
        if both is None:
            raise qjudge.RecordError(f"{path}: no prompt was computed both ways")
        cmp = few_texts(qjudge.compare_scores(*both, boot=boot))
        out[f"{path}:span"] = (cmp, within(cmp, MARGIN_SPAN))
        first = answers(ref, cold, warm, boot)
        out[f"{path}:answer"] = (first, within(first, MARGIN_ANSWER))
    # the same tokens decoded alone and one by one, against: behind windows that lost a part of their draft; on the busy server
    alone = qjudge.load_path(arm, "id", "short_cold_decode")
    for path, plain in (
        ("short_reject", alone),
        ("short_busy", {f"{w}{g}": r for w, r in alone.items() for g in GROUPS["I"]}),
    ):
        both = pair(ref, plain, records(arm, path))
        if both is None:
            raise qjudge.RecordError(f"{path}: no reply was decoded both ways")
        cmp = few_texts(qjudge.compare_scores(*both, boot=boot))
        out[f"{path}:decode"] = (cmp, within(cmp, MARGIN_SPAN))
    return out


def against(
    ref, base: Path, cand: Path, boot: int = qstats.BOOT
) -> dict[str, tuple[dict, qrule.Judged]]:
    """The candidate against the base on every short path."""
    out = {}
    for path in PATHS:
        both = pair(ref, records(base, path), records(cand, path))
        if both is None:
            raise qjudge.RecordError(f"{path}: no records of both arms")
        cmp = few_texts(qjudge.compare_scores(*both, boot=boot))
        out[path] = (cmp, within(cmp, MARGIN_SPAN))
    return out
