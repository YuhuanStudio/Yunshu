"""The ``kld`` stage: teacher-forced KL divergence of base and candidate against a reference.

Pure helpers (cache keys, cache completeness, loading, the verdict) live here; stages.py turns them into cells.
Cache: <KLD cache root>/<key>/<window id>.npz, key = sha of (engine source key, model identity,
the arm's environment, corpus sha, capture mode, tool version): the base arm runs once per main SHA.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

# v1 could rewrite a marked candidate's server back to the controller interpreter.
# Those receipts cannot qualify a dependency upgrade, even with the same source key.
# v2 did not count executed standard fp32 SDPA reference calls for Qwen3.5.
TOOL_VERSION = "3"
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402  (machine paths: one source)

CACHE_ROOT = host.KLD_CACHE
NOISE_FILE = Path(__file__).with_name("noise.json")
DEFAULT_EPS = 0.002
DEFAULT_TOP1_NOISE = 0.003
POSITION_SLACK = 128  # the server retokenizes the window text (and adds its own prefix tokens): a few dozen more


def cache_key(
    arm: str,
    source_key: str,
    model_identity: str,
    env: dict,
    corpus_sha: str,
    mode: str = "prefill",
    runtime: str = "",
) -> str:
    """``runtime``: the MLX stack of the arm's interpreter (``yunshu_verify.refcache.runtime_id``); required by the harness caller."""
    payload = json.dumps(
        [
            TOOL_VERSION,
            arm,
            source_key,
            model_identity,
            sorted(env.items()),
            corpus_sha,
            mode,
            runtime,
        ],
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def cache_dir(key: str, root: Path = CACHE_ROOT) -> Path:
    return root / key


def missing_windows(directory: Path, manifest: dict) -> list[str]:
    return [
        w["id"]
        for w in manifest["windows"]
        if not (directory / f"{w['id']}.npz").is_file()
    ]


def load_arm(
    directory: Path, manifest: dict, decode_steps: int = 0, any_tokenizer: bool = False
) -> dict:
    """Every manifest window of an arm; fails closed on a missing or malformed window (numpy: run under the
    engine interpreter, see analyze.py; yv itself runs on the system python). ``any_tokenizer``: the manifest's window sizes are those of the
    Flash-Next tokenizer; a model with another tokenizer (a dense qwen2.5 read 8428 positions for an 8192-token window) is held to the
    comparison itself instead (``stage.evaluate`` / ``metrics.summarize`` fail closed when the arms' position counts differ)."""
    import numpy as np

    from . import metrics

    gone = missing_windows(directory, manifest)
    if gone:
        raise RuntimeError(f"{directory.name}: incomplete, missing windows {gone[:5]}")
    out = {}
    for w in manifest["windows"]:
        with np.load(directory / f"{w['id']}.npz") as z:
            window = metrics.Window(
                z["ids"],
                z["lp"],
                z["next_lp"],
                z["tokens"],
                int(z["ref_calls"]) if "ref_calls" in z.files else None,
            )
            if (
                "gdn_exact_calls" in z.files
            ):  # hybrid reference window: GDN layers that ran the exact recurrence
                window.gdn_calls = int(z["gdn_exact_calls"])
        window.check()
        want = (
            decode_steps or w["tokens"]
        )  # a decode window has exactly its forced steps
        if not any_tokenizer and abs(window.ids.shape[0] - want) > (
            0 if decode_steps else POSITION_SLACK
        ):
            raise RuntimeError(
                f"{w['id']}: {window.ids.shape[0]} positions, expected {want}"
            )
        out[w["id"]] = window
    return out


def noise() -> dict:
    """eps and top-1 noise of the verdict: measured values from noise.json when present (their source is
    recorded there), the defaults otherwise."""
    if NOISE_FILE.is_file():
        doc = json.loads(NOISE_FILE.read_text())
        return dict(
            eps=float(doc["eps"]),
            top1_noise=float(doc["top1_noise"]),
            source=doc.get("source", ""),
        )
    return dict(
        eps=DEFAULT_EPS,
        top1_noise=DEFAULT_TOP1_NOISE,
        source="default (no measured noise.json)",
    )


def ref_engagement(ref: dict) -> int:
    """Reference-attention forwards over every ref window; fails closed when a window recorded none (the
    reference arm ran the engine's own attention, so it would equal base and make every KLD 0)."""
    idle = [i for i, w in ref.items() if not w.ref_calls]
    if idle:
        raise RuntimeError(
            f"ref not engaged: no reference attention call in windows {idle[:5]} (ref_calls missing or 0)"
        )
    no_gdn = [i for i, w in ref.items() if getattr(w, "gdn_calls", 1) == 0]
    if no_gdn:  # the reference would inherit the served tree's GatedDeltaNet (PM-KLDREF-INHERIT)
        raise RuntimeError(
            f"ref not engaged: the exact GatedDeltaNet recurrence never ran in windows {no_gdn[:5]}"
        )
    return sum(w.ref_calls for w in ref.values())


def evaluate(ref: dict, base: dict, cand: dict, eps: float, top1_noise: float) -> dict:
    """Metrics of base and cand against ref, cand against base, and the verdict."""
    from . import metrics

    engaged = ref_engagement(ref)

    ref_vs_base = metrics.summarize(ref, base)
    ref_vs_cand = metrics.summarize(ref, cand)
    ok, reasons = metrics.verdict(ref_vs_base, ref_vs_cand, eps, top1_noise)
    if ref_vs_base["kld_mean"] == 0 and ref_vs_cand["kld_mean"] == 0:
        # a reference with different arithmetic cannot match both arms exactly
        ok = False
        reasons.append(
            "ref not engaged: KLD(ref||base) and KLD(ref||cand) are exactly 0"
        )
    return dict(
        ref_attention_calls=engaged,
        passed=ok,
        reasons=reasons,
        eps=eps,
        top1_noise=top1_noise,
        ref_vs_base=ref_vs_base,
        ref_vs_cand=ref_vs_cand,
        base_vs_cand=metrics.summarize(base, cand),
    )
