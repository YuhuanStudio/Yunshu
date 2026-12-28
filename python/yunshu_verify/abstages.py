"""Stages of ``yunshu-verify ab`` beyond identity / apc / kld / speed: smoke, probe, memory, longqa and quality.

A mixin of ``abrun.Runner`` (it uses the runner's rounds, captures, jobs and verdict helpers).

* ``smoke``: both arms load and answer; ``--engaged`` checks (``log:REGEX``, ``spec:MODE``) judge the candidate.
* ``probe``: deterministic engine counters of a few short cold decodes per arm, compared by ``probe.compare`` (tokens/round,
  nodes/round, rounds, acceptance histogram; ms/round and tok/s within a tolerance). An arm that prints no counters hands over to
  the speed stage when the suite has one; otherwise there is no evidence and the stage fails.
* ``memory``: peak, footprint and idle excess of a context ladder per arm (``memory_ladder``); the candidate may use at most 3 % + 0.25 GiB more.
* ``longqa``: needle retrieval at long contexts per arm; the net difference in correct items is within 1.
* ``quality``: paired MMLU-Pro through ``scripts/research/accuracy/paired_eval.py``, one gpuq job per arm and round until both
  arms scored every item; the net difference in correct answers is within 1.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, cast

from . import REPO_ROOT, ab, paths, probe, queue
from .abhost import StageHost
from .gpuq import InfraError

if TYPE_CHECKING:
    pass

PAIRED = REPO_ROOT / "scripts/research/accuracy/paired_eval.py"
PAIRED_PY = paths.PAIRED_PY
QUALITY_PORT = 18996
QUALITY_ROUNDS = 6

_MISSING_DEPS = r"""
import re, sys, tomllib
from importlib import metadata
deps = tomllib.load(open(sys.argv[1], "rb"))["project"]["dependencies"]
names = [re.split(r"[ <>=!~;\[]", d.strip(), maxsplit=1)[0] for d in deps]
missing = []
for name in names:
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        missing.append(name)
print(" ".join(missing))
"""


def missing_deps(py: str, tree: Path) -> list[str]:
    """The tree's runtime dependencies (pyproject [project].dependencies) that ``py`` lacks: the quality server runs on a pinned
    interpreter, and a dependency it lacks kills every job at import, so the stage refuses before it queues GPU work."""
    if not Path(py).is_file() or not (tree / "pyproject.toml").is_file():
        return []
    out = subprocess.run(
        [py, "-I", "-c", _MISSING_DEPS, str(tree / "pyproject.toml")],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if out.returncode != 0:
        raise InfraError(f"quality: cannot check {py}'s packages: {out.stderr[-300:]}")
    return out.stdout.split()


TIMING_WORDS = re.compile(
    r"TTFT|stage |ms/round|tok/s|tps|ms\b", re.I
)  # the probe's timing flags (probe.compare wording)
ANNOTATIONS = ("device", "execution_device", "remote_host")


def strip_annotations(obj):
    """gpuq stamps every dict of a job's output rows with where it ran (device, execution_device, remote_host); evidence read back
    from those rows must not mistake the stamps for data (a string among the stage timings broke the probe comparison)."""
    if isinstance(obj, dict):
        return {k: strip_annotations(v) for k, v in obj.items() if k not in ANNOTATIONS}
    if isinstance(obj, list):
        return [strip_annotations(v) for v in obj]
    return obj


def engaged_specs(items: list[str]) -> tuple[list[str], list[str]]:
    """(log regexes, spec modes) of the ``--engaged`` items; ``field:`` read tfbench record keys that no longer exist and is refused."""
    logs, modes = [], []
    for it in items:
        kind, _, arg = it.partition(":")
        if kind == "log" and arg:
            re.compile(arg)
            logs.append(arg)
        elif kind == "spec" and arg:
            modes.append(arg)
        elif kind == "field":
            raise ValueError(
                "--engaged field:KEY=REGEX read tfbench record fields, which no longer exist; use log:REGEX or spec:MODE"
            )
        else:
            raise ValueError(f"--engaged {it!r}: expected log:REGEX or spec:MODE")
    return logs, modes


# Kernel fallbacks the engine declares on purpose (yunshu_engine.fallbacks kinds): the output is identical, so a candidate that records one the base
# (a tree from before the counting) did not is not a regression. Lead decision 2026-12-02: no lossy cast, an fp16 / fp32 ragged kernel is post-release perf.
DECLARED_FALLBACKS = {
    "qwen4_qsa_unplanned": "QSA plan declined; per-row selection",
    "qwen4_segment_eager": "Flash-Next segment remains eager",
    "moe_prefill_grouped_refused": "a routed block that never took the grouped prefill says so since 12-27; the path is unchanged",
    "gdn_verify_gate": "GDN verify uses upstream path",
    "spec_cache_cannot_trim": "Draft cache cannot roll back",
    "ragged_attention_dtype": "the MTP head's fp16 / fp32 attention runs masked SDPA (the ragged Metal kernels take bf16 only); draft-only, identity 0 mismatches, no cast (it would be lossy)",
}


class ExtraStages(StageHost):
    def capture_cell_evidence(self, cell: str, arm: str) -> dict | None:
        evs = [
            e
            for e in self.events("cell", timing=False, arm=arm, cell=cell)
            if e["variant"].startswith(arm + ".")
        ]
        return (evs[-1].get("probes_json") or {}) if evs else None

    def arm_fallbacks(self, arm: str) -> list[str] | None:
        """Kernel-fallback kinds (``yunshu_engine.fallbacks``) the arm recorded in ANY round's server log (union over rounds: a
        round's prompt lengths differ, so one round alone misses kinds); None when no round recorded any (reference cache, or a
        tree that predates the record)."""
        evs = [
            e
            for rnd in sorted(self.rounds_state)
            for e in (self.rounds_state[rnd].get("capture") or [])
            if e["t"] == "arm"
            and e.get("arm") == arm
            and e.get("kernel_fallbacks") is not None
        ]
        if not evs:
            return None
        return sorted({k for e in evs for k in e["kernel_fallbacks"]})

    def arm_declares_layers(self, arm: str) -> bool:
        """True when the arm's server logged the per-layer block declaration (``Layer blocks (...)``, MODM P0)."""
        evs = [
            e
            for e in (self.rounds_state.get(0, {}).get("capture") or [])
            if e["t"] == "arm" and e.get("arm") == arm
        ]
        return bool(evs and evs[-1].get("layer_declared"))

    def engagement_failures(self, need_arm: bool = False) -> list[str] | None:
        """Why the candidate did not run the path ``--engaged`` names (``log:REGEX`` lines in its server log, ``spec:MODE`` of its
        runner), read from the round-0 arm session. None when ``need_arm`` and that session has not recorded yet (nothing to judge)."""
        logs, modes = engaged_specs(list(getattr(self.a, "engaged", []) or []))
        if not (logs or modes):
            return []
        arm_evs = [
            e
            for e in (self.rounds_state.get(0, {}).get("capture") or [])
            if e["t"] == "arm" and e.get("arm") == "cand"
        ]
        if need_arm and not arm_evs:
            return None
        matches = (arm_evs[-1].get("log_matches") if arm_evs else None) or {}
        _, mode = self.arm_mode("cand")
        fail = [
            f"engaged: feature not engaged: no line matching {rx!r} in the candidate's server log"
            for rx in logs
            if not matches.get(rx)
        ]
        fail += [
            f"engaged: feature not engaged: candidate spec mode {mode!r} != {m!r}"
            for m in modes
            if mode != m
        ]
        return fail

    # -- smoke
    def stage_smoke(self) -> dict:
        fail, infra = self.hard(["ab_smoke"], ("base", "cand"), timing=False)
        nums: dict = {}
        if not (fail or infra):
            kinds = {arm: self.arm_fallbacks(arm) for arm in ("base", "cand")}
            if kinds["cand"] is not None and kinds["base"] is None:
                # a base arm served from the reference cache (or an older tree) has no fallback record: nothing to compare against
                nums["inconclusive"] = (
                    "the base arm recorded no kernel fallbacks (reference cache); rerun with --no-ref-cache to compare them"
                )
            elif kinds["cand"] is not None:
                new = sorted(
                    set(cast("list[str]", kinds["cand"]))
                    - set(cast("list[str]", kinds["base"]))
                )
                if not self.arm_declares_layers("base"):
                    skipped = [k for k in new if k.startswith("layer_native:")]
                    # a base from before the declaration emits none: nothing to compare, noted not failed
                    if skipped:
                        nums["layer_native_skipped"] = (
                            "base declares no layers (pre-P0 tree): not compared: "
                            + ", ".join(skipped)
                        )
                        new = [k for k in new if k not in skipped]
                declared = {
                    k: DECLARED_FALLBACKS[k] for k in new if k in DECLARED_FALLBACKS
                }
                # a declared, identical-output fallback a base from before the counting never recorded: noted, not failed
                if declared:
                    nums["declared_fallbacks"] = declared
                    new = [k for k in new if k not in declared]
                if new:
                    fail.append(
                        f"engaged: the candidate fell back to the upstream path where the base did not: {', '.join(new)} (Kernel fallback in its server log)"
                    )
            nums["kernel_fallbacks"] = kinds
        if getattr(self.a, "engaged_stage", None) and getattr(self.a, "engaged", None):
            # judged on that stage's own server logs, not on this single-row round-0 log
            nums["engaged_stage"] = self.a.engaged_stage
        elif not (fail or infra) and getattr(self.a, "engaged", None):
            fail.extend(self.engagement_failures() or [])
            nums["engaged"] = list(self.a.engaged)
            nums["engaged_ok"] = not fail
        elif getattr(self.a, "engaged_na", None):
            # recorded: the change is not behind an engaged path
            nums["engaged_na"] = self.a.engaged_na
        nums["engaged_spec_mode"] = {
            "base": self.arm_mode("base")[1],
            "cand": self.arm_mode("cand")[1],
        }
        return self.stage_result("smoke", fail, infra, nums)

    # -- probe
    def stage_probe(self) -> dict:
        fail, infra = self.hard(["ab_probe"], ("base", "cand"), timing=False)
        if fail or infra:
            return self.stage_result("probe", fail, infra, {})
        summ = {
            arm: strip_annotations(self.capture_cell_evidence("ab_probe", arm) or {})
            for arm in ("base", "cand")
        }
        has_speed = any(
            s in self.stages for s in ("speed", "speed_long", "speed_ttft_long")
        )
        for arm, s in summ.items():
            if "no_counters" not in s and not s.get("cells"):
                return self.stage_result(
                    "probe", [], [f"the {arm} arm's probe cell recorded no summary"], {}
                )
        for arm, s in summ.items():
            if "no_counters" in s:
                reason = f"no counter evidence ({arm}): {s['no_counters']}"
                # an arm that prints no round counters cannot be compared by counters; the speed stage decides
                if has_speed:
                    return self.stage_result(
                        "probe",
                        [],
                        [],
                        {"inconclusive": reason + "; the speed stage decides"},
                    )
                return self.stage_result("probe", [reason], [], {})
        if (
            not (summ["base"].get("stage_lines") or summ["cand"].get("stage_lines"))
            and summ["base"].get("fmt") == "none"
            and summ["cand"].get("fmt") == "none"
        ):
            reason = "no TTFT stage evidence (neither arm prints fn_ttft / turn stages lines)"
            if has_speed:
                return self.stage_result(
                    "probe",
                    [],
                    [],
                    {"inconclusive": reason + "; the speed stage decides"},
                )
            return self.stage_result("probe", [reason], [], {})
        tol = {}
        if getattr(self.a, "probe_ms_tol", None) is not None:
            tol["ms_pct"] = float(self.a.probe_ms_tol)
        cmp_ = probe.compare(summ["base"], summ["cand"], tol)
        moved = cmp_["moved"]
        nums = {**cmp_["numbers"], "moved": moved}
        if has_speed:
            # a single request's stage times, TTFT, ms/round and tok/s are timing: noise on identical engines (an A/A flagged +11 ms of
            # wait_first); with a speed stage in the suite it decides them. The deterministic counters (tokens, nodes, rounds,
            # acceptance histogram) stay the probe's verdict.
            timing = [m for m in moved if TIMING_WORDS.search(m)]
            moved = [m for m in moved if m not in timing]
            if timing:
                nums["timing_flags_left_to_speed"] = timing
        if not moved:
            return self.stage_result("probe", [], [], nums)
        return self.stage_result("probe", [*moved, "run the speed stage"], [], nums)

    # -- memory
    def memory_stage(self, name: str, cell: str) -> dict:
        fail, infra = self.hard([cell], ("base", "cand"), timing=False)
        if fail or infra:
            return self.stage_result(name, fail, infra, {})
        vals: dict[str, dict[str, float]] = {"base": {}, "cand": {}}
        evidence: dict[str, dict[str, float]] = {"base": {}, "cand": {}}
        for arm in vals:
            for e in self.events("metric", timing=False, arm=arm, cell=cell):
                if e.get("kind") == "memory" and e["name"] in ab.MEM_EVIDENCE:
                    evidence[arm][
                        f"{e['name']}@{e['ctx']}" if e.get("ctx") else e["name"]
                    ] = float(e["value"])
                if e.get("kind") == "memory" and (
                    e["name"] in ab.MEM_GATED
                    or e["name"].startswith(ab.MEM_OWNER_PREFIX)
                ):
                    key = f"{e['name']}@{e['ctx']}" if e.get("ctx") else e["name"]
                    vals[arm][key] = float(e["value"])
        cmp_ = ab.memory_compare(vals["base"], vals["cand"])
        fail = [
            f"{r['metric']}: {r['base_gib']} -> {r['cand_gib']} GiB (+{r['delta_gib']}, limit {r['limit_gib']})"
            for r in cmp_["regressions"]
        ]
        fail += [f"missing {m}" for m in cmp_["missing"]]
        if not cmp_["cells"]:
            fail.append("no memory metrics in either arm")
        return self.stage_result(
            name, fail, [], {"cells": cmp_["cells"], "not_gated": evidence}
        )

    def stage_memory(self) -> dict:
        return self.memory_stage("memory", "ab_memory")

    def stage_memory_long(self) -> dict:
        return self.memory_stage("memory_long", "ab_memory_long")

    # -- longqa
    def stage_proxy(self) -> dict:
        """M9 + M10: teacher-forced needle logprob at fixed depths and mean accepted length per round on fixed greedy prompts, base vs cand."""
        from .executors import proxy

        cell = "ab_proxy"
        fail, infra = self.hard(
            [cell, "ab_declp"], ("basepin", "candpin"), timing=False
        )
        if fail or infra:
            return self.stage_result("proxy", fail, infra, {})
        b, c = self.capture("basepin", cell), self.capture("candpin", cell)
        if b is None or c is None:
            return self.stage_result(
                "proxy", [], ["the base or candidate proxy capture is missing"], {}
            )
        unpinned = [
            a for a, d in (("basepin", b), ("candpin", c)) if not d.get("depth_pinned")
        ]
        # no proof the pin engaged means it did not: the numbers could vary with wall time
        if unpinned:
            return self.stage_result(
                "proxy",
                [
                    f"the draft-depth pin did not engage on {', '.join(unpinned)} (no pin line in the server log)"
                ],
                [],
                {},
            )
        r = proxy.compare(b, c)
        nums = {
            **r["numbers"],
            "na": r["na"],
            # prompts neither arm drafted on (no indexed MTP head, GS-9B-NODRAFT): M10 is N/A there, not a failure
        }
        if (
            r["one_sided"] and self.base.commit == self.cand.commit
            # the same tree drafted on one side only: the tool or the machine, not the change
        ):
            return self.stage_result(
                "proxy",
                [],
                [f"same tree, drafter on one arm only: {'; '.join(r['one_sided'])}"],
                nums,
            )
        db, dc = (
            self.capture("basepin", "ab_declp"),
            self.capture("candpin", "ab_declp"),
        )
        if db is None or dc is None:
            return self.stage_result(
                "proxy",
                [],
                ["the base or candidate decode-vs-prefill capture is missing"],
                nums,
            )
        from .executors import declp

        d = declp.compare_profiles(
            db, dc
        )  # M32: cand - base of the per-position gap, bit-equal
        nums["declp"] = d["numbers"]
        return self.stage_result(
            "proxy", [*r["moved"], *r["one_sided"], *d["moved"]], [], nums
        )

    def stage_agentic(self) -> dict:
        """M12: per-turn gold logprob and top-k KLD on the fixed agent transcripts, and the grammar validity rate, base vs cand."""
        from . import agentic

        cell = "ab_agentic"
        evs = [
            e
            for a in ("base", "cand")
            for e in self.events("cell", timing=False, arm=a, cell=cell)
            if e["variant"].startswith(a + ".")
        ]
        if evs and all(
            e["status"] == "N/A" for e in evs
        ):  # the card declares no tools: nothing to replay, not a tool problem
            why = "; ".join(sorted({r for e in evs for r in e.get("reasons") or []}))
            return {"name": "agentic", "status": "N/A", "reasons": [why], "numbers": {}}
        fail, infra = self.hard([cell], ("base", "cand"), timing=False)
        if fail or infra:
            return self.stage_result("agentic", fail, infra, {})
        b, c = self.capture("base", cell), self.capture("cand", cell)
        if b is None or c is None:
            return self.stage_result(
                "agentic", [], ["the base or candidate agentic capture is missing"], {}
            )
        r = agentic.compare(b, c)
        return self.stage_result(
            "agentic",
            [*r["moved"], *[f"missing {m}" for m in r["missing"]]],
            [],
            r["numbers"],
        )

    def stage_modal(self) -> dict:
        """M13: the fixed corpus embedded by each arm, cosine of every text's vector base vs cand."""
        from . import modal

        cell = "ab_embed"
        evs = [
            e
            for a in ("base", "cand")
            for e in self.events("cell", timing=False, arm=a, cell=cell)
            if e["variant"].startswith(a + ".")
        ]
        if evs and all(
            e["status"] == "N/A" for e in evs
        ):  # a chat model: nothing to embed, not a tool problem
            why = "; ".join(sorted({r for e in evs for r in e.get("reasons") or []}))
            return {"name": "modal", "status": "N/A", "reasons": [why], "numbers": {}}
        fail, infra = self.hard([cell], ("base", "cand"), timing=False)
        if fail or infra:
            return self.stage_result("modal", fail, infra, {})
        b, c = self.capture("base", cell), self.capture("cand", cell)
        if b is None or c is None:
            return self.stage_result(
                "modal", [], ["the base or candidate embedding capture is missing"], {}
            )
        r = modal.compare(b, c)
        return self.stage_result(
            "modal",
            [*r["moved"], *[f"missing {m}" for m in r["missing"]]],
            [],
            r["numbers"],
        )

    def stage_longqa(self) -> dict:
        cell = "ab_needle"
        fail, infra = self.hard([cell], ("base", "cand"), timing=False)
        if fail or infra:
            return self.stage_result("longqa", fail, infra, {})
        b, c = self.capture("base", cell), self.capture("cand", cell)
        if b is None or c is None:
            return self.stage_result(
                "longqa", [], ["the base or candidate needle capture is missing"], {}
            )
        r = ab.needle_compare(b, c)
        fail = [f"missing {m}" for m in r["missing"]]
        if not r["ok"] and not fail:
            fail.append(
                f"net {r['net']:+d} correct items (base {r['base_correct']}, cand {r['cand_correct']}) outside +-{r['allowed']}"
            )
        return self.stage_result("longqa", fail, [], r)

    # -- quality
    def quality_file(self, arm: str) -> Path:
        return self.dir / "quality" / "mmlu_pro" / f"{arm}.jsonl"

    def quality_counts(self) -> dict[str, int]:
        out = {}
        for arm in ("base", "cand"):
            rows = queue.read_events_any(self.quality_file(arm))
            out[arm] = len(
                {
                    r["id"]
                    for r in rows
                    if r.get("kind") == "q"
                    and not r.get("error")
                    and r.get("correct") is not None
                }
            )
        return out

    def stage_quality(self) -> dict:
        n = int(getattr(self.a, "mmlu_n", None) or 200)
        thinking = (
            bool(getattr(self.a, "quality_thinking", False))
            or self.a.suite == "quality-think"
        )
        max_tokens = 16384 if thinking else 2048
        if self.a.suite == "quality-think" and not getattr(self.a, "mmlu_n", None):
            n = 300
        arms = {"base": self.base, "cand": self.cand}
        for name, arm in arms.items():
            py = arm.python or PAIRED_PY
            lacking = missing_deps(py, arm.path)
            if lacking:
                raise InfraError(
                    f"quality: {py} lacks {', '.join(lacking)} that the {name} tree needs; sync it to the tree's lock "
                    "(uv export --frozen --no-dev --no-hashes --no-emit-project --extra vision --extra compression | uv pip sync --python PY -)"
                )
        reasons: list[str] = []
        big = bool(self.entry.get("mem_gb", 0) >= 40)
        for rnd in range(1, QUALITY_ROUNDS + 1):
            counts = self.quality_counts()
            todo = [a for a in ("base", "cand") if counts[a] < n]
            if not todo:
                break
            for name in todo:
                if self.over_budget():
                    return self.stage_result(
                        "quality",
                        [],
                        [],
                        {"counts": counts},
                        [
                            "the GPU budget (--budget-min) was used up before every item was scored"
                        ],
                    )
                arm = arms[name]
                py = arm.python or PAIRED_PY
                env = dict(
                    self.env, **(self.base_env if name == "base" else self.cand_env)
                )
                argv = [
                    "env",
                    f"PAIRED_TREE={arm.path}",
                    f"PAIRED_OUT={self.dir / 'quality'}",
                    f"PAIRED_PORT_LAST={QUALITY_PORT}",
                    f"PAIRED_MAX_TOKENS={max_tokens}",
                    f"PAIRED_THINKING={1 if thinking else 0}",
                    f"PAIRED_PY={py}",
                    py,
                    str(PAIRED),
                    "run",
                    "--bench",
                    "mmlu_pro",
                    "--mmlu-n",
                    str(n),
                    "--arm",
                    name,
                    "--model",
                    str(self.model_dir),
                    "--model-name",
                    self.model_dir.name,
                    "--budget-min",
                    "14",
                    "--concurrency",
                    "8",
                    "--port",
                    "18990",
                    *[x for k, v in sorted(env.items()) for x in ("--env", f"{k}={v}")],
                ]
                rec = self.submit_raw(
                    f"q.{name}.r{rnd}",
                    argv,
                    timeout_min=20,
                    mem_gb=queue.mem_gb(self.entry, self.a.models_dir)
                    + (8 if big else 0),
                    out_name=f"q.{name}.r{rnd}.out",
                    expect_complete=False,
                )
                self.gpu_s += rec["gpu_s"] if not rec.get("counted") else 0.0
                rec["counted"] = True
                self.jobs.append(rec["job"])
                if rec["rc"] != 0:
                    reasons.append(
                        f"quality {name} round {rnd}: job {rec['job']} {rec['state']} rc={rec['rc']}: {rec.get('tail', '')[-300:]}"
                    )
                    break
            if reasons:
                break
        counts = self.quality_counts()
        q = ab.quality_compare(
            queue.read_events_any(self.quality_file("base")),
            queue.read_events_any(self.quality_file("cand")),
            n,
            1,
        )
        nums = {**q, "counts": counts}
        if reasons:
            return self.stage_result("quality", [], reasons, nums)
        if not q["complete"]:
            return self.stage_result(
                "quality",
                [],
                [
                    f"incomplete after {QUALITY_ROUNDS} rounds: scored {q['n']}/{n} paired items"
                ],
                nums,
            )
        if not q["ok"]:
            return self.stage_result(
                "quality",
                [
                    f"net {q['net']:+d} correct (base {q['base_correct']}, cand {q['cand_correct']}) outside +-{q['allowed']}"
                ],
                [],
                nums,
            )
        return self.stage_result("quality", [], [], nums)
