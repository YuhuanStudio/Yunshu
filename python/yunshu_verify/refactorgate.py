"""The default gate of a candidate whose commits all declare themselves lossless or a refactor: refactor equivalence (``refequiv``) first.

A commit declares it with a subject starting ``refactor`` (optionally ``refactor(scope):``) or a ``Lossless: yes`` trailer line; a
``Lossless: no`` trailer declares the opposite. EVERY engine-touching non-merge commit of ``base..cand`` must declare lossless (one
undeclared or ``no`` commit means the candidate is not declared lossless: fail closed; docs / tests / scripts commits and merges need none). ``scripts/dev/commit_lossless_check.py`` is the commit-msg check that makes
the declaration mandatory for a commit touching engine code, so the default does not depend on an author remembering a convention.
The dispatch trace of a decode round and a prefill span must be identical and the host time within noise; and the arms must share kernel bodies and dependencies; only then are the speed stages (paired
wall-clock pairs) skipped. Equal dispatch names alone do not bound device runtime. A
trace that differs, or an unclear host time, runs the whole suite as given. ``--refactor`` forces the gate, ``--no-refequiv`` skips it.
"""

from __future__ import annotations

import re

SPEED_STAGES = ("speed", "speed_long", "speed_ttft_long", "gspec_speed", "conc")
_SUBJECT = re.compile(r"^refactor(\([^)]*\))?[:!]", re.I)
_TRAILER = re.compile(r"^lossless:\s*yes\s*$", re.I | re.M)
_TRAILER_NO = re.compile(r"^lossless:\s*no\b", re.I | re.M)


def declares_lossless(message: str) -> bool:
    if _TRAILER_NO.search(message or ""):
        return False
    subject = (message or "").strip().splitlines()[0] if (message or "").strip() else ""
    return bool(_SUBJECT.match(subject) or _TRAILER.search(message or ""))


def range_declares_lossless(commits: list[tuple[str, list[str]]]) -> tuple[bool, str]:
    """(every engine-touching commit of the range declares lossless, why). ``commits`` is (message, changed paths) of each non-merge commit.
    A commit touching only documentation / tests / scripts / the verify tool (impact.classify) needs no declaration; a range with no
    engine-touching commit declares nothing."""
    from . import impact

    engine = [
        (m, n)
        for m, n in commits
        if (m or "").strip()
        and (lambda i: i.everything or i.models)(impact.classify(n))
    ]
    if not engine:
        return False, "no engine-touching commit to read a declaration from"
    undeclared = [
        m.strip().splitlines()[0][:60] for m, _ in engine if not declares_lossless(m)
    ]
    if undeclared:
        return (
            False,
            f"{len(undeclared)} of {len(engine)} engine commit(s) do not declare lossless (first: {undeclared[0]!r})",
        )
    return True, f"all {len(engine)} engine commit(s) declare lossless"


def range_commits(base: str, cand: str, git) -> list[tuple[str, list[str]]]:
    """(message, changed paths) of every non-merge commit of ``base..cand`` (``git`` is abrun.git)."""
    out = git(
        "log", "--no-merges", "--name-only", "--format=%x01%B%x02", f"{base}..{cand}"
    )
    commits = []
    for block in out.split("\x01")[1:]:
        msg, _, names = block.partition("\x02")
        commits.append((msg, [n for n in names.split("\n") if n.strip()]))
    return commits


def stages_after_gate(
    stages: list[str], results: list[dict], runtime_differs: bool = False
) -> tuple[list[str], str]:
    """The stages still to run after refequiv (every mode PASS, shared runtime, no request for speed pairs), and why."""
    if runtime_differs:
        return list(
            stages
        ), "runtime source may differ under identical traces: speed pairs retained"
    if results and all(
        r["status"] == "PASS" and not r.get("speed_pairs") for r in results
    ):
        kept = [s for s in stages if s not in SPEED_STAGES]
        if len(kept) != len(stages):
            return (
                kept,
                "refequiv PASS (dispatch traces identical, host time within noise): speed stages skipped",
            )
        return kept, "refequiv PASS"
    return list(stages), "refequiv asks for the speed pairs: suite unchanged"


PREFILL_KINDS = (
    "ttft_cold",
    "ttft_prefix",
)  # paired-speed workloads that are prefill kernels on a fresh prompt or a fresh tail
# Settings read only while the drafter is built or sized (engine.py -> serving_kernels / mtp_head / dflash_row / dspark): they cannot move a
# prompt-processing step or the first token (that comes from the prefill logits, before any draft), so an env-only A/B of one of them
# (same code on both arms) cannot move a warm TTFT either. Anything not listed keeps its warm cell.
DECODE_ONLY_ENV = ("YUNSHU_MTP_BLOCK_SIZE",)


def decode_only_env_change(
    base: str | None, cand: str | None, base_env, cand_env
) -> bool:
    """True when both arms run the same code and every setting that differs between the arms is in DECODE_ONLY_ENV (fails closed otherwise)."""
    if not base or base != cand:
        return False

    def keys(envs) -> dict[str, str]:
        return dict(e.split("=", 1) for e in envs or () if "=" in e)

    b, c = keys(base_env), keys(cand_env)
    diff = {k for k in b.keys() | c.keys() if b.get(k) != c.get(k)}
    return bool(diff) and diff <= set(DECODE_ONLY_ENV)


# A dispatch trace names kernels, grids and shapes, not their bodies or the MLX build under them: an arm pair that differs in any of these
# can move a prefill with an identical trace, so the proxy must never skip a wall pair for it.
RUNTIME_PATHS = (
    "python/yunshu_engine/kernels/",
    "python/yunshu_engine/blocks/",
    "uv.lock",
    "pyproject.toml",
)
RUNTIME_SUFFIXES = (".metal", ".mm", ".cpp", ".h")


def runtime_may_differ(base: str | None, cand: str | None, git_names=None) -> bool:
    """True unless the two arms provably share the runtime: the same spec, or two commits whose diff touches no kernel source, dependency lock
    or native source. An arm that is not a commit (a checkout path), an own-venv marker, or a failed git call all count as different (fail closed)."""
    if not base or not cand:
        return True
    if base == cand:
        return False
    if git_names is None:
        git_names = _git_diff_names
    try:
        names = git_names(base, cand)
    except Exception:
        return True
    if names is None:
        return True
    return any(
        n.startswith(RUNTIME_PATHS)
        or n.endswith(RUNTIME_SUFFIXES)
        or (n.startswith("python/yunshu_engine/arch/") and "/kernels/" in n)
        for n in names
    )


def _git_diff_names(base: str, cand: str) -> list[str] | None:
    import subprocess
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    for spec in (base, cand):
        if (Path(spec).exists() and Path(spec).is_dir()) or (
            Path(spec) / ".verify-own-venv"
        ).exists():
            return None
    r = subprocess.run(
        ["git", "diff", "--name-only", base, cand],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    return r.stdout.split() if r.returncode == 0 else None


def equivalent_everywhere(results: list[dict], runtime_differs: bool) -> bool:
    """True when EVERY probed mode passed refequiv with no request for speed pairs (decode and prefill dispatch traces identical, host
    time within noise) and the arms share the runtime (no kernel source, lock or native diff): then no speed cell can move, declared or
    not. A commit that forgot to declare itself a refactor gets the same cheap gate; anything else keeps its pairs (fails closed)."""
    return (
        bool(results)
        and not runtime_differs
        and all(
            r.get("status") == "PASS"
            and not r.get("speed_pairs")
            and all(
                isinstance(t, dict) and t.get("equal") is True
                for t in (r.get("dispatch_trace") or {}).values()
            )
            and len(r.get("dispatch_trace") or {}) >= 2
            for r in results
        )
    )


PREFILL_STAGES = ("speed_ttft_long",)  # a gpuq cell stage that is only cold TTFT


def has_prefill_speed(stages: list[str]) -> bool:
    return any(s in ("speed", *PREFILL_STAGES) for s in stages)


def prefill_skips(
    stages: list[str],
    results: list[dict],
    decode_only: bool = False,
    runtime_differs: bool = False,
) -> tuple[list[str], list[str], str]:
    """(workload kinds to drop, stages to drop, why). Only when EVERY probed mode captured a prefill step with a non-empty KV
    (``prefill_nth`` >= 2) and its dispatch trace (kernel, grid, threadgroup) is identical: otherwise nothing is dropped (fails closed)."""
    if runtime_differs:
        return (
            [],
            [],
            "the arms differ in kernel source, dependency lock or runtime: a kernel body or MLX build can move a prefill with an identical dispatch trace, every TTFT cell runs",
        )
    bad = [
        r.get("mode", "?")
        for r in results
        if not (
            int(r.get("prefill_nth") or 1) >= 2
            and isinstance(r.get("dispatch_trace", {}).get("prefill"), dict)
            and r["dispatch_trace"]["prefill"].get("equal") is True
        )
    ]
    if not results or bad:
        return (
            [],
            [],
            (
                "prefill dispatch trace differs or was not probed on a non-empty KV"
                + (f" ({','.join(bad)})" if bad else "")
                + ": every TTFT cell runs"
            ),
        )
    drop = [s for s in stages if s in PREFILL_STAGES]
    if decode_only:
        return (
            [*PREFILL_KINDS, "ttft_warm"],
            drop,
            "identical code, only decode-only settings differ and the prefill trace is identical: every TTFT cell skipped (none can move)",
        )
    return (
        list(PREFILL_KINDS),
        drop,
        "prefill dispatch trace identical at a chunk with a non-empty KV: cold and cached-prefix TTFT cells skipped (the change cannot reach them)",
    )
