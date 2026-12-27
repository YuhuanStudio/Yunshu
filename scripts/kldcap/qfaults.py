"""CPU fault audit of stored quality captures, read-only. Never changes a verdict threshold.

python -m kldcap.qfaults --base DIR --ref DIR --texts-ref DIR --out REPORT.json
Noise is a top-K-plus-tail approximation: Gaussian perturbations of the retained log
probabilities and a single bucket for all unrecorded tokens, then renormalization.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from . import qjudge, qlong, qplan, qrule


def noise(ref, recs: dict, strength: float, seed: int = 132) -> dict:
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(recs)
    for wid, rec in sorted(out.items()):
        lp = rec["lp"].astype(np.float64)
        delta = rng.normal(0, strength, (len(lp), lp.shape[1] + 1))
        tail = np.maximum(1 - np.exp(lp).sum(axis=1), 1e-30)
        shifted = np.concatenate([lp, np.log(tail)[:, None]], axis=1) + delta
        peak = shifted.max(axis=1)
        normalizer = peak + np.log(np.exp(shifted - peak[:, None]).sum(axis=1))
        changed = shifted[:, :-1] - normalizer[:, None]
        order = np.argsort(-changed, axis=1, kind="stable")
        pos = rec["pos"].astype(np.int64)
        r = ref[qplan.ref_wid(wid)]
        # The true next token gets its top-K perturbation, or the common tail perturbation.
        target = r.tokens[np.minimum(pos + 1, len(r.tokens) - 1)]
        hit = rec["ids"] == target[:, None]
        next_delta = np.where(
            hit.any(axis=1),
            np.take_along_axis(delta, hit.argmax(axis=1)[:, None], axis=1)[:, 0],
            delta[:, -1],
        )
        rec["lp"] = np.take_along_axis(changed, order, axis=1).astype(rec["lp"].dtype)
        rec["ids"] = np.take_along_axis(rec["ids"], order, axis=1)
        rec["next_lp"] = (rec["next_lp"] + next_delta - normalizer).astype(
            rec["next_lp"].dtype
        )
    return out


def verdict(ref, base, cand, path: str, boot: int) -> dict:
    try:
        if path == "long_prefill":
            cmp = qlong.compare(ref, base, cand)
        else:
            cmp = qjudge.compare_scores(
                qjudge.scores(ref, base), qjudge.scores(ref, cand), boot=boot
            )
        judged = qrule.judge(cmp, path)
        return {
            "verdict": judged.verdict,
            "reason": judged.reason,
            "t": judged.t,
            "tokens": cmp["tokens"],
            "base_kld": cmp["base"]["kld"],
            "cand_kld": cmp["cand"]["kld"],
        }
    except (qjudge.RecordError, ValueError, IndexError) as exc:
        return {"verdict": "INCONCLUSIVE", "reason": str(exc)}


def audit(
    ref, base: dict[str, dict], long_records: dict | None = None, boot: int = 300
) -> list[dict]:
    rows = []

    def add(fault, strength, path, b, c, expected="reject"):
        result = verdict(ref, b, c, path, boot)
        if path == "long_prefill" and fault.startswith("one long text"):
            text = fault.rsplit(": ", 1)[1]
            part = qlong.compare(ref, b, c)["texts"][text]
            result["changed_text_kld_pct"] = 100 * part["kld"]
            result["changed_text_top1_points"] = 100 * part["top1"]
        if fault.startswith("one path only"):
            result["untouched_prefill_verdict"] = verdict(
                ref, prefill, prefill, "prefill", boot
            )["verdict"]
        rows.append(
            dict(
                fault=fault,
                strength=strength,
                path=path,
                expected=expected,
                finding=expected == "reject" and result["verdict"] == "PASS",
                **result,
            )
        )

    prefill = base["prefill"]
    add("unchanged capture", 0, "prefill", prefill, prefill, "PASS")
    for strength in (0.001, 0.01, 0.05, 0.1, 0.3, 1.0, 3.0):
        # Small perturbations can lie below the gate's published size floor.
        add(
            "Gaussian logits noise (top-K + tail)",
            strength,
            "prefill",
            prefill,
            noise(ref, prefill, strength),
            "measure" if strength < 0.1 else "reject",
        )
    broken = copy.deepcopy(prefill)
    first = sorted(broken)[0]
    broken[first]["tokens"][10] += 1
    add("wrong input token at one position", "1 token", "prefill", prefill, broken)
    broken = copy.deepcopy(prefill)
    broken[first]["pos"][10] = broken[first]["pos"][11]
    add("wrong canonical position", "1 position", "prefill", prefill, broken)
    broken = copy.deepcopy(prefill)
    broken[first]["lp"][10, 0] = np.nan
    add("NaN", "1 log probability", "prefill", prefill, broken)
    broken = copy.deepcopy(prefill)
    for key, value in broken[first].items():
        broken[first][key] = value[:-1]
    add("truncated capture", "1 scored position", "prefill", prefill, broken)
    broken = copy.deepcopy(prefill)
    for value in broken[first].values():
        value[[10, 11]] = value[[11, 10]]
    add(
        "row permutation preserving position association",
        "2 rows",
        "prefill",
        prefill,
        broken,
        "PASS",
    )
    broken = copy.deepcopy(prefill)
    for key in ("tokens", "ids", "lp", "next_lp"):
        broken[first][key][[10, 11]] = broken[first][key][[11, 10]]
    add("row swap assigned to wrong positions", "2 rows", "prefill", prefill, broken)
    decode = base["decode"]
    add(
        "one path only: decode corrupted, prefill unchanged",
        1.0,
        "decode",
        decode,
        noise(ref, decode, 1.0),
    )
    worse = noise(ref, prefill, 1.0)
    add(
        "base and candidate exchanged (improvement)",
        1.0,
        "prefill",
        worse,
        prefill,
        "PASS",
    )
    if long_records is not None:
        add(
            "unchanged long texts",
            0,
            "long_prefill",
            long_records,
            long_records,
            "PASS",
        )
        text = sorted(w for w in long_records if w.startswith("text-"))[0]
        for strength in (0.1, 1.0, 3.0):
            broken = dict(long_records)
            broken.update(noise(ref, {text: long_records[text]}, strength))
            add(
                f"one long text only: {text}",
                strength,
                "long_prefill",
                long_records,
                broken,
                "measure" if strength == 0.1 else "reject",
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--texts-ref", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--boot", type=int, default=300)
    a = p.parse_args(argv)
    if any(
        a.out.resolve().is_relative_to(root.resolve())
        for root in (a.base, a.ref, a.texts_ref)
        if root is not None
    ):
        p.error("--out must be outside the read-only capture directories")
    ref = qjudge.load_ref(a.ref)
    if a.texts_ref:
        ref |= qjudge.load_ref(a.texts_ref)
    qjudge.check_whole(ref, a.base, ("prefill", "decode"))
    base = {
        path: qjudge.load_path(a.base, "id", path) for path in ("prefill", "decode")
    }
    long_records = qlong.records(a.base) if a.texts_ref else None
    rows = audit(ref, base, long_records, a.boot)
    result = dict(
        rule=qrule.VERSION,
        base=str(a.base),
        reference=str(a.ref),
        texts_reference=str(a.texts_ref),
        seed=132,
        bootstrap=a.boot,
        approximation="top-K + one residual bucket; Gaussian logit noise renormalized",
        rows=rows,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("| fault | strength | verdict |")
    print("| --- | --- | --- |")
    for row in rows:
        print(
            f"| {row['fault']} | {row['strength']} | {row['verdict']}{' FINDING' if row['finding'] else ''} |"
        )
    return 1 if any(row["finding"] for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
