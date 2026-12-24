"""Speed, concurrency and round-profile stages of ``abrun.Runner`` (a mixin)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

from . import ab, queue
from .abhost import StageHost
from .abplan import (
    APC_RESIDENT_GB,
    RESIDENT_MAX_GB,
    SPEED_STALL_MIN,
    arm_plan,
    conc_streams,
)
from .gpuq import InfraError


def harness_refusal(tree: Path, spec_file: Path) -> str | None:
    """Ask the harness tree itself (``speed-pairs-worker --check``, CPU only, no model) whether it can run this spec; the reason when it cannot.
    A tree older than the planner has no ``--check`` and refuses too: planner and harness must come from one snapshot."""
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "yunshu_verify",
            "speed-pairs-worker",
            "--spec",
            str(spec_file),
            "--check",
        ],
        env=dict(os.environ, PYTHONPATH=f"{tree / 'python'}:{tree}"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if r.returncode == 0:
        return None
    tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or ["no output"]
    return f"the harness tree {tree} cannot run this speed spec (planner and harness differ): {tail[0][:200]}"


class SpeedStages(StageHost):
    def speed_stage(self, name: str) -> dict:
        cells = list(ab.STAGES[name]["cells"])
        tol = (
            float(ab.STAGES[name].get("tol", self.tol))
            if self.a.speed_tol is None
            else self.tol
        )
        fail, infra = (
            self.hard(cells, ("base", "cand"), timing=True)
            if any(self.rounds_state[r]["timing"] for r in self.rounds_state)
            else ([], [])
        )
        rejected = [r for st in self.rounds_state.values() for r in st["reasons"]]
        usable = [r for r, st in self.rounds_state.items() if st["timing"] is not None]
        if fail:
            return self.stage_result(name, fail, [], {})
        if len(usable) < 2:
            return self.stage_result(
                name,
                [],
                infra if not rejected else [],
                {},
                rejected or ["fewer than 2 usable rounds"],
            )
        metrics = [
            e for e in self.events("metric", timing=True) if e["cell_id"] in cells
        ]
        series = ab.series_of(metrics, cells)
        init_series = {
            k: {
                **v,
                "base": [
                    x
                    for x, r in zip(v["base"], v["rounds"], strict=True)
                    if r < self.rounds
                ],
                "cand": [
                    x
                    for x, r in zip(v["cand"], v["rounds"], strict=True)
                    if r < self.rounds
                ],
            }
            for k, v in series.items()
        }
        sp = ab.speed_compare(init_series, tol)
        nums = {"cells": sp["cells"], "rounds": len(usable), "tol_pct": tol}
        conf = None
        if sp["regressions"] and not sp["missing"] and not self.over_budget():
            sus = sorted({r["metric"] for r in sp["regressions"]})
            cell_ids = sorted({series[k]["cell"] for k in sus})
            first = self.next_round
            for _ in range(ab.CONFIRM_ROUNDS):
                rnd, self.next_round = self.next_round, self.next_round + 1
                arms = arm_plan(
                    [s for s in self.stages if s == name],
                    rnd,
                    spec_off=False,
                    only_cells=cell_ids,
                    capture=False,
                )
                self.run_round(rnd, arms, tag="c")
            metrics = [
                e for e in self.events("metric", timing=True) if e["cell_id"] in cells
            ]
            series2 = ab.series_of(metrics, cells)
            if all(
                sum(r >= first for r in series2[k]["rounds"]) == ab.CONFIRM_ROUNDS
                for k in sus
            ):
                cf = ab.speed_compare(
                    {k: series2[k] for k in sus}, tol, robust_keys=sus
                )
                keep = [r for r in sp["cells"] if r["metric"] not in set(sus)]
                nums["cells"] = keep + cf["cells"]
                conf = {
                    "extra_rounds": ab.CONFIRM_ROUNDS,
                    "cells": sus,
                    "initial_regressions": sp["regressions"],
                    "confirmed_verdict": "regression"
                    if cf["regressions"]
                    else "neutral",
                }
                nums["confirmation"] = conf
                sp = {
                    "regressions": cf["regressions"],
                    "missing": cf["missing"],
                    "cells": nums["cells"],
                }
                series = {**series, **series2}
            else:
                return self.stage_result(
                    name,
                    [],
                    [],
                    nums,
                    [
                        "the confirmation rounds were rejected or incomplete: "
                        + "; ".join(
                            r
                            for st in self.rounds_state.values()
                            for r in st["reasons"]
                        )[:400]
                    ],
                )
        # no cell measured because the arms' sessions or cells did not run (a model that does not load, a decode that stopped): say that, not "no comparable metrics"
        if not sp["cells"] and infra:
            return self.stage_result(name, [], infra, nums)
        fail = [
            f"{r['metric']}: {r['base_median']} -> {r['cand_median']} ({r['delta_pct']:+.1f}%, limit {r['limit_pct']:.1f}%)"
            for r in sp["regressions"]
        ]
        fail += [f"missing {m}" for m in sp["missing"]]
        if not sp["cells"]:
            fail.append("no comparable speed metrics")
        if (
            name in ab.GSPEC_STAGES
        ):  # the spec-on arm must have drafted and accepted on the copy prompts
            nums["spec"] = {
                "cand": self.spec_check(cells, True, self.speed_counts, fail)
            }
        noisy = ab.noisy_cells(sp["cells"], series) if not fail else []
        warm_cached: dict[str, dict[str, list]] = {}
        # a warm TTFT that swings between rounds is first a question about the CACHE: did every round restore the same number of tokens?
        for e in metrics:
            if e.get("cached_tokens") is not None:
                warm_cached.setdefault(
                    e["name"] + "@" + str(e.get("size", "")), {}
                ).setdefault(e.get("arm", "?"), []).append(e["cached_tokens"])

        def cache_note(metric_name: str) -> str:
            for k, by_arm in warm_cached.items():
                size = k.split("@", 1)[1]
                if (
                    metric_name == f"ttft_warm_s@{size}"
                    and len({v for vs in by_arm.values() for v in vs}) > 1
                ):
                    return f"; cached_tokens varied per round ({by_arm}): the cache restored a different prefix in different rounds, not process variance"
            return ""

        inc = [
            f"{r['metric']}: noise +-{r['noise_pct']:.1f}% is above the {ab.NOISE_MAX_PCT:.1f}% bound (rounds {r['round_deltas_pct']}){cache_note(r['metric'])}; not a verdict, rerun quiet"
            for r in noisy
        ]
        if rejected and not inc:
            inc = (
                [r for r in rejected if "timing not trusted" in r][:1]
                and [
                    "some rounds were rejected as untrusted timing: "
                    + "; ".join(rejected)[:300]
                ]
                if len(usable) < self.rounds
                else []
            )
        return self.stage_result(name, fail, infra if not fail else [], nums, inc)

    def cell_est_s(self, cell_id: str, overrides: dict) -> float:
        """A cell's declared est_s, raised to the token-sized estimate for a ttft cell (its sizes come from ``--ctx`` or the spec)."""
        from . import pairedspeed as ps

        cell = self.cells[cell_id]
        if cell.params.get("mode") != "ttft":
            return cast("float", cell.est_s)
        toks = (
            (overrides.get(cell_id) or {}).get("tokens")
            or cell.params.get("tokens")
            or []
        )
        return cast(
            "float",
            max(
                cell.est_s,
                ps.ttft_cell_est_s(toks, int(cell.params.get("max_reps", 5))),
            ),
        )

    def stage_speed(self) -> dict:
        """The paired speed stage between two canaries: a machine whose speed drifted over the stage cannot give a verdict (M6). The canaries are taken INSIDE
        the speed job, before its servers load and after they stop, so they bracket exactly the attempt that gave the numbers: the former separate jobs ran
        up to six hours apart across a contended first attempt and its rerun (fv2-negctrl4-4pct-fn: pre 402-579% foreign CPU at 18:06, post at 00:05) and
        each waited its own turn in the queue."""
        from . import canary

        out = self.stage_speed_pairs()
        pre, post = out["numbers"].pop("canary_samples", (None, None))
        ok, why = canary.in_band(pre, post)
        out["numbers"]["canary"] = {"pre": pre, "post": post, "in_band": ok, "why": why}
        if not ok and out["status"] in (
            "PASS",
            "FAIL",
        ):  # a result already INFRA / INCONCLUSIVE keeps its own reason
            return self.stage_result(
                "speed",
                [],
                [],
                out["numbers"],
                [
                    f"canary: {why}",
                    *(f"(was {out['status']}) " + r for r in out["reasons"][:3]),
                ],
            )
        return out

    def stage_speed_pairs(self, stage: str = "speed") -> dict:
        """The paired-speed stage, plus the ``--engaged-stage`` check on this stage's own candidate server logs."""
        return self.apply_engaged_stage(stage, self._stage_speed_pairs(stage))

    def apply_engaged_stage(self, stage: str, out: dict) -> dict:
        """``--engaged-stage STAGE``: the ``--engaged log:REGEX`` items are judged on the candidate server logs of that stage (a feature that prints only when several rows
        run together, e.g. the conc stage's stacked layers, never shows in the single-row round-0 captures smoke reads). Fails closed: a stage that recorded no candidate log
        proves nothing."""
        if getattr(self.a, "engaged_stage", None) != stage:
            return out
        from .abstages import engaged_specs

        logs, _ = engaged_specs(list(getattr(self.a, "engaged", []) or []))
        files = sorted((self.dir / "logs").glob(f"{self.run_id}_{stage}_cand_*.log"))
        text = "\n".join(f.read_text(errors="replace") for f in files)
        fail = (
            [
                f"engaged: --engaged-stage {stage}: the stage recorded no candidate server log (it did not run): nothing proves the path"
            ]
            if not files
            else [
                f"engaged: feature not engaged: no line matching {rx!r} in the candidate's {stage} server logs ({len(files)} log(s))"
                for rx in logs
                if not re.search(rx, text)
            ]
        )
        out["numbers"]["engaged"] = list(getattr(self.a, "engaged", []) or [])
        out["numbers"]["engaged_stage"] = stage
        out["numbers"]["engaged_ok"] = not fail
        if fail:
            out["status"], out["reasons"] = (
                "FAIL",
                [*fail, *([] if out["status"] == "PASS" else out["reasons"])],
            )
        return out

    def _stage_speed_pairs(self, stage: str = "speed") -> dict:
        """TTFT and decode speed of base and candidate: both servers resident, interleaved single requests, engine-side numbers, an
        adaptive stop on the bootstrap interval (``pairedspeed``). One gpuq job, at the idle-gated (quiet) timing priority."""
        from . import pairedspeed as ps

        conc = (
            stage == "conc"
        )  # the conc stage: warm simultaneous streams, not TTFT sizes
        key = "conc.pairs" if conc else "speed.pairs"
        tol = (
            float(ab.STAGES[stage].get("tol", self.tol))
            if self.a.speed_tol is None
            else self.tol
        )
        sizes = (
            [ps.CONC_SIZE]
            if conc
            else ps.ctx_sizes(self.a.ctx, getattr(self.a, "short", False))
        )  # token targets, fitted to the served tokenizer by the worker
        window_dropped: list[int] = []
        # every sized cell fits the model window at plan time (composed length), not 11 minutes into the job
        if not conc:
            from .abrun import WINDOW_MARGIN, model_window

            sizes, window_dropped = ps.fit_sizes(
                sizes, model_window(self.model_dir), 160, WINDOW_MARGIN
            )
        loads = (
            1 + 2 * (ps.RESIDENCIES - 1) if self.resident() else 4
        )  # every residency restart loads both arms
        long_pairs = int(getattr(self.a, "long_pairs", 0) or 0)
        plan = ps.plan_long(
            sizes,
            self.resident(),
            long_pairs,
            # a 32K+ target: budget, chunk and timeout from the prefill cost, not the short-prompt constants
        )
        budget = (
            float(self.a.budget_min) * 60
            if self.a.budget_min
            else (
                plan.get("budget_s")
                or (ps.BUDGET_S if self.resident() else ps.BUDGET_ALTERNATING_S)
            )
        )
        streamed = None
        if not conc and stage == "speed" and self.entry.get("streamed_giant"):
            # a 100+ GB expert-streamed checkpoint: one sample takes 15-45 s, the generic protocol fitted one group in its budget (1 pair per cell, 'time budget').
            # Cells, block size, groups and budget come from the model's own history; the plan says up front what MDE it can reach.
            hist = ps.history_costs(self.dir.parent, str(self.entry["id"]))
            # cold 8K and zh only when asked for
            ssizes = [s for s in sizes if s < ps.LONG_TOKENS] if self.a.ctx else [1024]
            streamed = ps.streamed_plan(
                hist,
                tol,
                ssizes or [1024],
                allow_underpowered=bool(getattr(self.a, "allow_underpowered", False)),
            )
            self.log(streamed["line"])
            if streamed["refused"]:
                raise InfraError(
                    f"{streamed['line']}: pass --allow-underpowered to run it and state that MDE"
                )
            budget = (
                float(self.a.budget_min) * 60
                if self.a.budget_min
                else float(streamed["budget_s"])
            )
        resid = None
        if (
            not conc
            and stage == "speed"
            and not streamed
            and self.entry.get("speed_profile") == "residencies"
            and self.resident()
        ):
            # the speed level differs from one server process to the next (Qwen3-Omni): the interval counts processes, so the profile restarts both arms many times
            rsizes = [s for s in sizes if s < ps.LONG_TOKENS] if self.a.ctx else [8192]
            rdir = self.dir.parent
            resid = ps.residency_plan(
                ps.history_costs(rdir, str(self.entry["id"])),
                ps.history_residency_sigma(rdir, str(self.entry["id"])),
                tol,
                sizes=rsizes or [8192],
                allow_underpowered=bool(getattr(self.a, "allow_underpowered", False)),
            )
            self.log(resid["line"])
            if resid["refused"]:
                raise InfraError(
                    f"{resid['line']}: pass --allow-underpowered to run it and state that MDE"
                )
            budget = (
                float(self.a.budget_min) * 60
                if self.a.budget_min
                else float(resid["budget_s"])
            )
        spec: dict[str, Any] = {
            "run_id": self.run_id,
            "model_dir": str(self.model_dir),
            "arms": [self.arm_spec({"name": n}) for n in ("base", "cand")],
            "workloads": resid["workloads"]
            if resid
            else streamed["workloads"]
            if streamed
            else [
                w.__dict__ | {}
                for w in (
                    ps.conc_workloads(streams=conc_streams(self.a))
                    if conc
                    else ps.default_workloads(
                        sizes,
                        decode_pairs=60 if self.resident() else ps.DECODE_PAIRS_ALT,
                        bodies=sorted(ps.agent_bodies()),
                        resident=self.resident(),
                        long_pairs=long_pairs,
                    )
                )
                if w.kind not in (getattr(self.a, "skip_ttft_prefill", None) or ())
                and w.name not in (getattr(self.a, "drop_cells", None) or ())
            ],
            "bodies_dir": os.environ.get(ps.AGENT_BODIES_ENV) or None,
            "tol_pct": tol,
            "budget_s": budget,
            "resident": self.resident(),
            "log_dir": str(self.dir / "logs"),
            "log_stage": stage,
            "pipelinable": ps.pipelinable(self.entry),
            # the worker samples the machine canary before its servers load and after they stop
            "canary": stage == "speed",
        }
        if self.resident():
            # Two servers on one GPU: each sizes its prefix cache for itself alone ("half of the memory left after the weights": 32 GiB on the 27B), and since C23 (entry cap 16 to 256) the cache fills
            # toward that budget, so two resident 27B arms no longer fit (fv2-aa-27b-1204: 117.7 GB peak against 92 declared, 33.7 GB of the job swapped, A/A void). The same budget on both arms,
            # unless a setting names its own: the warm cells need a few entries of a few GiB each (a 32K prompt is 2 GiB of KV).
            for arm in spec["arms"]:
                arm["env"].setdefault("YUNSHU_APC_MEMORY_GB", str(APC_RESIDENT_GB))
        if resid:
            spec["residencies"] = resid["residencies"]
        if streamed:
            spec["chunk"] = streamed["chunk"]
        elif plan:
            spec["chunk"] = plan["chunk"]
        job_timeout_min = (
            budget + ps.LOAD_S * loads + 2 * plan.get("block_s", 0)
        ) / 60 + 10
        spec["job_timeout_s"] = (
            job_timeout_min * 60
            # the worker ends itself before the queue's timeout (pairedspeed.set_deadline)
        )
        spec["workloads"], na_cells = ps.split_warm(
            spec["workloads"], self.entry.get("apc_warm_na")
        )
        spec["workloads"], na_long = ps.split_long_decode(
            spec["workloads"], self.entry.get("traits", ())
        )
        na_cells = {**na_cells, **na_long}
        if na_cells and not spec["workloads"]:
            why = next(iter(na_cells.values()))
            self.log(f"{stage}: not applicable on {self.entry['id']}: {why}")
            return {
                "name": stage,
                "status": "N/A",
                "reasons": [why],
                "numbers": {"not_applicable": na_cells},
            }
        spec_file = self.dir / f"{key}.spec.json"
        spec_file.write_text(json.dumps(spec, indent=1))
        tree = self.queue_tree()
        if refusal := harness_refusal(tree, spec_file):
            # at plan time, not hours later in the speed job (fixpath6: ValueError decode_ctx)
            raise InfraError(refusal)
        argv = [
            "env",
            f"PYTHONPATH={tree / 'python'}:{tree}",
            sys.executable,
            "-m",
            "yunshu_verify",
            "speed-pairs-worker",
            "--spec",
            str(spec_file),
            "--events",
            "{out}",
        ]
        mem = self.speed_mem_gb() * (2 if self.resident() else 1)
        for attempt in range(
            1 + ab.TIMING_RETRIES
        ):  # a contended or paused job is not a timing measurement: rerun it
            akey = key if attempt == 0 else f"{key}.r{attempt}"
            rec = self.submit_raw(
                akey,
                argv,
                timeout_min=job_timeout_min,
                mem_gb=mem,
                out_name=f"{akey}.events.jsonl",
                quiet=True,
                stall_min=SPEED_STALL_MIN,
            )
            self.gpu_s += float(rec.get("gpu_s") or 0)
            if not (rec.get("contended") or rec.get("paused")) or self.over_budget():
                break
        rows = [
            e
            for e in queue.read_events_any(Path(rec["events"]))
            if e.get("t") == "result"
        ]
        if not rec.get("complete") or not rows:
            why = f"the paired speed job did not finish: {rec.get('tail') or rec.get('state')}"
            part, lines = ps.rows_from_events(
                queue.read_events_any(Path(rec["events"])),
                [ps.Workload(**w) for w in spec["workloads"]],
                tol,
                spec.get("chunk", 1) if not self.resident() else 1,
            )
            # pairs were measured: report them (INCONCLUSIVE, never a verdict) instead of a bare INFRA
            if part:
                return self.stage_result(
                    stage,
                    [],
                    [],
                    {
                        "pairs": part,
                        "partial": True,
                        "resident": self.resident(),
                        "tol_pct": tol,
                    },
                    [why, *lines],
                )
            return self.stage_result(stage, [], [why], {})
        res = rows[-1]
        canaries = {
            e.get("phase"): {m: e.get(m) for m in ("matmul_ms", "copy_gbps")}
            for e in queue.read_events_any(Path(rec["events"]))
            if e.get("t") == "canary" and "error" not in e
        }
        nums = {
            "pairs": res["rows"],
            "resident": res["resident"],
            "tol_pct": tol,
            "client_wall_is_secondary": True,
            "canary_samples": (canaries.get("pre"), canaries.get("post")),
        }
        if resid:
            nums["residency_plan"] = {
                k: resid[k]
                for k in (
                    "residencies",
                    "budget_s",
                    "expected_mde",
                    "underpowered",
                    "line",
                )
            }
        if streamed:
            nums["streamed_plan"] = {
                k: streamed[k]
                for k in (
                    "groups",
                    "chunk",
                    "budget_s",
                    "expected_mde",
                    "underpowered",
                    "line",
                )
            }
        if window_dropped:
            nums["window_dropped"] = {
                ps.tokensize.fmt_tokens(
                    s
                ): "prompt + generation + margin exceed the model window"
                for s in window_dropped
            }
        if na_cells:
            # dropped at plan time: the prefix cache of this model cannot hold a warm prompt
            nums["not_applicable"] = na_cells
        if not conc and ps.short_only(sizes):
            nums["short_only"] = (
                True  # no 32K+ cell: the verdict is labelled (long-requests-first)
            )
        if not self.resident():
            nums["excluded_cells"] = [
                f"{k}: {ps.SWAP_EXCLUDED_WHY}" for k in ps.SWAP_EXCLUDED
            ]
        arm_settings = {
            e["arm"]: e["settings"]
            for e in queue.read_events_any(Path(rec["events"]))
            if e.get("t") == "arm" and e.get("settings") is not None
        }
        if arm_settings:
            nums["settings"] = (
                # the non-default settings each arm's server reported running with
                arm_settings
            )
        if rec.get("contended") or rec.get("paused"):
            # still contended after the automatic reruns: the host, not the change, shaped these numbers. Void as ENV (never a FAIL, never counted as noise).
            nums["env_void"] = True
            nums["measured_verdict"] = res["verdict"]
            return self.stage_result(
                stage, [], [], nums,
                [f"ENV: the host was busy during the measurement (job CPU-contended or paused, {1 + ab.TIMING_RETRIES} attempts): timing not trusted, rerun when quiet (the measured verdict was {res['verdict']})"],
            )  # fmt: skip
        if res.get("pipelined"):
            # per arm: samples, decode steps, pipelined steps, samples with none
            nums["pipelined_steps"] = res["pipelined"]
        off_path = [
            f"{r['metric']}: {r['why']}" for r in res.get("rows", []) if r.get("infra")
        ]
        # a decode sample on the un-pipelined path of a model that pipelines: not a measurement of what users get
        if off_path:
            return self.stage_result(stage, [], off_path, nums)
        if res["verdict"] == "N/A":
            # every cell of the stage is not applicable to this model: the suite's verdict ignores it, and is N/A itself if
            # nothing else measured
            return {
                "name": stage,
                "status": "N/A",
                "reasons": res["why"],
                "numbers": nums,
            }
        if res["verdict"] == "FAIL":
            return self.stage_result(stage, res["why"], [], nums)
        return self.stage_result(stage, [], [], nums, list(res["why"]))

    def resident(self) -> bool:
        """Both arms fit on the GPU together (twice the model's measured peak within the resident ceiling)."""
        return 2 * self.speed_mem_gb() <= RESIDENT_MAX_GB

    def speed_mem_gb(self) -> float:
        from . import pairedspeed as ps

        """The paired speed job runs short requests: it reserves the plain measured peak, not the 128K peak a memory_long stage of the same suite needs."""
        return max(
            # a catalog row's measured per-arm memory of a RESIDENT speed run (with the pinned prefix cache)
            float(self.entry.get("speed_mem_gb") or 0.0),
            queue.mem_gb(
                self.entry,
                self.a.models_dir,
                "speed_long" in self.stages
                or "speed_ttft_long" in self.stages
                or any(
                    ps.is_long(s)
                    for s in ps.ctx_sizes(self.a.ctx, True)
                    # the default 32K cell keeps the plain reservation: a 32K KV is a few GB, the long headroom is the 128K peak and would end the resident mode of every 27B A/B
                ),
            ),
        )

    def stage_gspec_speed(self) -> dict:
        return self.known_spec_gap("gspec_speed") or self.speed_stage("gspec_speed")

    def stage_speed_long(self) -> dict:
        return self.speed_stage("speed_long")

    def stage_speed_ttft_long(self) -> dict:
        return self.speed_stage("speed_ttft_long")

    def stage_conc(self) -> dict:
        return self.stage_speed_pairs("conc")

    def diagnostic(self, stage: str) -> None:
        cell = ab.STAGES[stage]["cells"][0]
        for i, mode in enumerate(("gaps", "stages")):
            arms = [{"name": f"cand-{mode}", "cells": [cell]}]
            self.run_round(100 + i, arms, tag="d")

    def stage_round_profile(self) -> dict:
        cell = "ab_round_profile"
        fail, infra, nums = [], [], {"diagnostic_only": True, "candidate_only": True}
        for i in (100, 101):
            st = self.rounds_state.get(i)
            evs = [
                e
                for e in ((st or {}).get("capture") or [])
                if e["t"] == "cell" and e["cell_id"] == cell
            ]
            if not evs:
                infra.append(f"{cell} has no result in round {i}")
            for e in evs:
                if e["status"] == "FAIL":
                    fail.append(
                        f"{e['arm']}: {'; '.join(e.get('reasons') or [])[:300]}"
                    )
                elif e["status"] != "PASS":
                    infra.append(
                        f"{e['arm']}: {e['status']} {'; '.join(e.get('reasons') or [])[:200]}"
                    )
                else:
                    nums[e["arm"]] = e.get("probes_json")
        return self.stage_result("round_profile", fail, infra, nums)
