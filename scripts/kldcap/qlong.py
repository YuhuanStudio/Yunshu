"""Forty more long texts, eight of each kind (``scripts/data/quality_long.jsonl``), a capture part of their own: server ``L``, one cold prefill of 16,000 tokens each (``long_texts``).

Together with the 17K and the 65K window they decide ``long_prefill``. Every text gives one value, log(KLD of the arm / KLD of the base), and weighs the same: a
difference that belongs to the arithmetic shows as a mean over texts, one that belongs to a text as spread (``qrule.judge``). The part has its own directory and
fingerprint; adding or changing it touches no other capture."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from . import qjudge, qplan, qstats

CORPUS_FILE = Path(__file__).resolve().parents[1] / "data" / "quality_long.jsonl"
SERVER = "L"
GROUP = "longtexts"
GROUPS = (GROUP,)
PATH = "long_texts"
RECORDED = {GROUP: (PATH,)}
TEACHERS = 8
STRATA = [*qjudge.STRATA, "text"]
WINDOWS = {
    "long-0": "17K window",
    "long-1": "65K window",
}  # the main corpus' long texts
FLIPPED = (
    "top-1 changed on 2 % of the long texts"  # the positive control of the rule by text
)
DEEP = "top-1 changed on 2 % behind token 16,384 only"  # must not PASS
BANDS = {  # position bands of the long prompts
    "below 4K": (0, 4096),
    "4K to 16K": (4096, 16384),
    "above 16K": (16384, 1 << 40),
}
END = 2048  # the last tokens of a prompt: other kernels compute them, and the answer comes from there
LAST = "last 2,048"
BAND_TOKENS = 1000  # a text with fewer positions in a band has no value there


def corpus() -> list[dict]:
    return [json.loads(x) for x in CORPUS_FILE.read_text().splitlines() if x.strip()]


def sha() -> str:
    h = hashlib.sha256(CORPUS_FILE.read_bytes())
    h.update(inspect.getsource(qplan.canonical).encode())
    h.update(inspect.getsource(build).encode())
    return h.hexdigest()[:12]


def beside(arm: Path) -> Path:
    return arm.with_name(f"{arm.name.removesuffix('.ran')}.texts-{sha()}")


def build(tok) -> list[qplan.Group]:
    out = []
    for w in corpus():
        ids = qplan.canonical(tok, w["text"])
        out.append(
            qplan.Group(
                GROUP,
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
    return out


def behind_a_restore(tok, kind: str) -> list[qplan.Group]:
    """The texts on a server with a prefix cache (``kind``: ``qplan.APC_LONG``): the first half of a text, then the whole of it, whose second half is computed behind the
    restored first. No reply is scored: 768 steps on each of forty texts would take longer than everything else."""
    out = []
    for w in corpus():
        ids = qplan.canonical(tok, w["text"])
        half = qplan.stable_cut(tok, ids, len(ids) // 2 // 64 * 64)
        seed = qplan.Req(w["id"] + "#seed", tok.decode(ids[:half]), half, ids[:half], [], ids[half - qplan.TAIL : half], 1, seed=True)  # fmt: skip
        whole = qplan.Req(w["id"], w["text"], len(ids), ids, [], ids[-qplan.TAIL :], 1, record_prefill=True)  # fmt: skip
        out += [qplan.Group(kind, [seed]), qplan.Group(kind, [whole])]
    return out


def kinds() -> dict[str, str]:
    """Every text ``long_prefill`` is judged on, and what kind of text it is."""
    return WINDOWS | {w["id"]: w["kind"] for w in corpus()}


JUDGED = ("long_prefill", "apc_long_prefill")  # by text


def records(arm: Path, path: str = "long_prefill") -> dict[str, dict]:
    """The windows and the texts of a path; those of ``long_prefill`` are a capture of their own."""
    own = qjudge.load_path(arm, "id", path)
    return own | (
        qjudge.load_path(beside(arm), "id", PATH) if path == "long_prefill" else {}
    )


def compare(
    ref,
    base: dict[str, dict],
    arm: dict[str, dict],
    shared: bool = False,
    path: str = "long_prefill",
) -> dict:
    """The comparison of ``path`` by text, in the shape ``qrule.judge`` reads: the cell ``kld`` is the mean of log(KLD arm / KLD base) over the texts, ``top1``
    the mean loss of top-1 agreement, their errors come from the spread between texts. The arms' own KLD is the geometric mean over texts. ``shared``: the arms may
    be of two capture levels, whose windows end at different places; what both have is compared."""
    names, rows, same, moved, tokens = kinds(), [], [], [], 0
    parts: dict[str, dict] = {}
    tp_of: dict[
        str, tuple
    ] = {}  # a text's own part, kept for ``qrule6``: its KLDs and their errors
    for name in names:
        mine = [
            {w: r for w, r in recs.items() if qplan.ref_wid(w) == name}
            for recs in (base, arm)
        ]
        if not all(mine):
            raise qjudge.RecordError(f"{path}: {name} was not captured")
        for recs in mine:
            _check_whole(ref, name, recs, path)
        same_tokens = qjudge.common if shared else qjudge.align
        b, a = same_tokens(*(qjudge.scores(ref, m, STRATA) for m in mine))
        if not (b.kld.any() and a.kld.any()):
            raise qjudge.RecordError(f"{path}: {name} is the reference itself")
        rows.append([f(x) for x in (b, a) for f in (_kld, _top1, _nll)])
        same.append(b.identical(a))
        kind = "windows" if name in WINDOWS else names[name]
        tp = _part(b, a)
        tp_of[name] = tp
        parts[name] = dict(of="text", texts=[tp])
        parts.setdefault(kind, dict(of="kind", texts=[]))["texts"] += [tp]
        assert b.keys is not None
        pos = b.keys % 10_000_000
        ends = pos.max() + 1
        for band, (low, high) in (BANDS | {LAST: (ends - END, ends)}).items():
            inside = (pos >= low) & (pos < high)
            if inside.sum() >= BAND_TOKENS:
                parts.setdefault(band, dict(of="band", texts=[]))["texts"] += [
                    _part(b, a, inside)
                ]
        moved.append(float(np.mean(b.kld != a.kld)))
        tokens += len(b)
    v = np.array(rows)
    loss = dict(
        kld=np.log(v[:, 3] / v[:, 0]),
        top1=v[:, 1] - v[:, 4],
        nll=(v[:, 5] - v[:, 2]) / v[:, 0],  # of the true next token, in KLDs
    )
    cells = {}
    for cell, x in loss.items():
        se = max(float(x.std(ddof=1) / np.sqrt(len(x))), qstats.SE_FLOOR)
        cells[cell] = dict(diff=float(x.mean()), se=se, t=float(x.mean()) / se)
    return dict(
        identical=all(same),
        cells=cells,
        tmax=max(c["t"] for c in cells.values()),
        tokens=tokens,
        moved=float(np.median(moved)),
        base=_means(v[:, :3]),
        cand=_means(v[:, 3:]),
        parts={n: _joined(**p) for n, p in parts.items()},
        texts={
            n: dict(
                kind=k,
                base=float(r[0]),
                kld=float(np.expm1(loss["kld"][i])),
                top1=float(loss["top1"][i]),
                arm=float(
                    r[3]
                ),  # both arms' own KLD and top-1, and the error of this text alone:
                top1_base=float(
                    r[1]
                ),  # what ``qrule6`` reads to put N on the ratio of section 2
                top1_arm=float(r[4]),  # without changing anything rule 5 judges
                block_se=float(tp_of[n][1]),
                top1_se=float(tp_of[n][3]),
                blocks=blocks_of(b),
            )
            for i, ((n, k), r) in enumerate(zip(names.items(), v, strict=True))
        },
    )


def _check_whole(ref, name: str, recs: dict[str, dict], path: str) -> None:
    """The record of a text holds all of it, that of a window all but the forced reply; behind a restore from half of the text on at the latest."""
    n = len(ref[name].ids) if name in ref else 0
    missing = 0 if name not in WINDOWS else 2 * qplan.STEPS["long"]
    pos = np.sort(recs[name]["pos"]) if name in recs else np.zeros(0)
    first, last = (int(pos[0]), int(pos[-1])) if len(pos) else (0, -1)
    latest = 0 if path == "long_prefill" else n // 2
    if (
        last < max(n - missing, 1) - 1
        or first > latest
        or not np.array_equal(pos, np.arange(first, last + 1))
    ):
        raise qjudge.RecordError(
            f"{path}: {name} holds {len(pos)} of {n} positions, {first} to {last}"
        )


def blocks_of(b: qstats.ArmScores, inside=None) -> int:
    """How many of rule 5's blocks fall inside one text, or inside a band of it -- the same count the
    error of ``_part`` is computed from, published so that ``qrule6`` can tell a text that has a spread
    of its own from one that holds a single block."""
    m = np.ones(len(b), bool) if inside is None else inside
    return int(len(np.unique(b.block[m])))


def _part(b: qstats.ArmScores, a: qstats.ArmScores, inside=None) -> tuple:
    """(log ratio of the KLD, its error, loss of top-1, its error, KLD of the base) of one text or of a band of it. The errors come from blocks inside the text: they say
    how well this text's difference is known, not what another text would show."""
    m = np.ones(len(b), bool) if inside is None else inside
    _, at = np.unique(b.block[m], return_inverse=True)

    def error(x: np.ndarray, base: np.ndarray, ratio: float) -> float:
        rest = np.bincount(at, x) - ratio * np.bincount(at, base)
        k = len(rest)
        return float(np.sqrt(k / max(k - 1, 1) * (rest**2).sum()) / base.sum())

    kb, ka = (np.maximum(x.kld[m], 1e-300) for x in (b, a))
    ratio = float(ka.sum() / kb.sum())
    lost = b.top1[m] - a.top1[m]
    one = np.ones(len(lost))
    top1 = float(lost.mean())
    return float(np.log(ratio)), error(ka, kb, ratio) / ratio, top1, error(lost, one, top1), float(kb.mean())  # fmt: skip


def _joined(of: str, texts: list[tuple]) -> dict:
    v = np.array(texts)
    kld, top1 = float(v[:, 0].mean()), float(v[:, 2].mean())
    se = [max(float(np.sqrt((v[:, i] ** 2).sum()) / len(v)), qstats.SE_FLOOR) for i in (1, 3)]  # fmt: skip
    base = float(np.exp(np.log(v[:, 4]).mean()))
    return dict(of=of, n=len(v), base=base, kld=kld, kld_t=kld / se[0], top1=top1, top1_t=top1 / se[1])  # fmt: skip


def _kld(x: qstats.ArmScores) -> float:
    return max(float(x.kld.mean()), 1e-12)


def _top1(x: qstats.ArmScores) -> float:
    return float(x.top1.mean())


def _nll(x: qstats.ArmScores) -> float:
    return float(x.reg.mean())


def _means(v: np.ndarray) -> dict:
    return dict(
        kld=float(np.exp(np.log(v[:, 0]).mean())),
        top1=float(v[:, 1].mean()),
        nll=float(v[:, 2].mean()),
    )


def lines(cmp: dict) -> list[str]:
    """Every text beside the mean: a loss in one kind of text is seen here even when the mean hides it."""
    by: dict[str, list[str]] = {}
    for name, x in cmp["texts"].items():
        by.setdefault(x["kind"], []).append(
            f"{name} {100 * x['kld']:+.1f}/{100 * x['top1']:+.2f}"
        )
    out = []
    for kind, texts in by.items():
        mine = [x for x in cmp["texts"].values() if x["kind"] == kind]
        mean = np.expm1(np.mean([np.log1p(x["kld"]) for x in mine]))
        base = np.mean([x["base"] for x in mine])
        out.append(
            f"  {kind:11} KLD base {base:.4f}  mean {100 * mean:+5.1f} %   "
            + "  ".join(texts)
        )
    for name, x in cmp["parts"].items():
        if x["of"] == "band":
            out.append(
                f"  {name:11} mean {100 * np.expm1(x['kld']):+5.1f} %  top-1 {100 * x['top1']:+.2f}   over {x['n']} text{'s' if x['n'] > 1 else ''}"
            )
    return out
