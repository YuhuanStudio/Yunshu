"""KLD reference and KLD stages of ``abrun.Runner`` (a mixin)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from . import REPO_ROOT, ab, queue
from .abhost import StageHost
from .abplan import job_label, save_state


class KldStages(StageHost):
    def queue_tree(self) -> Path:
        return queue.TREE or REPO_ROOT

    def submit_raw(
        self,
        key: str,
        argv: list[str],
        *,
        timeout_min: float,
        mem_gb: float,
        out_name: str,
        expect_complete: bool = True,
        quiet: bool = False,
        stall_min: float | None = None,
    ) -> dict:
        """One gpuq job that is not an arm session: resumable by key; the record says whether it finished and wrote its complete row."""
        d = self.dir
        rec = self.state["jobs"].get(key, {})
        if rec.get("final"):
            return cast("dict[str, Any]", rec)
        out = d / out_name
        if not rec.get("job"):
            out.write_text("")
            run_argv = [str(a).replace("{out}", str(out)) for a in argv]
            jid = self.gq.submit(
                job_label(self.a.label, key),
                run_argv,
                timeout_min=timeout_min,
                mem_gb=mem_gb,
                stall_min=stall_min or queue.STALL_MIN,
                priority=self.a.priority,
                quiet=quiet,
                out=out,
                expect_complete=expect_complete,
                cwd=self.queue_tree(),
                workload=str(self.entry["id"]),
            )
            rec = {"job": jid, "events": str(out)}
            self.state["jobs"][key] = rec
            save_state(d, self.state)
            self.log(f"submitted {key} -> {jid}")
        j = self.gq.wait(rec["job"])
        self.refuse_cancelled(j)
        rows = queue.read_events_any(Path(rec["events"]))
        rec = {
            **rec,
            "final": True,
            "complete": any(r.get("complete") is True for r in rows)
            or not expect_complete,
            "state": j.state,
            "rc": j.rc,
            "contended": bool(j.contended),
            "paused": bool(j.d.get("pauses") or j.d.get("paused")),
            "gpu_s": queue.job_gpu_s(j.d),
            "job": j.id,
        }
        if not rec["complete"] or j.rc != 0:
            rec["tail"] = self.gq.log_tail(j.id, 6)
        self.state["jobs"][key] = rec
        save_state(d, self.state)
        return rec

    def kld_ref_stage(self, decode: bool) -> dict:
        from . import abkld

        name = "kld_ref_decode" if decode else "kld_ref"
        why = abkld.applicable(str(self.model_dir), decode)
        arith = bool(getattr(self.a, "arith_change_ok", False))
        if why:
            note = f"n/a: {why}"
            if arith:
                return self.stage_result(
                    name,
                    [note + " (--arith-change-ok needs the reference check)"],
                    [],
                    {"applicable": False},
                )
            return self.stage_result(
                name, [], [], {"applicable": False}, [note + "; nothing was measured"]
            )
        arms, manifest, _ident, steps = abkld.arms_of(self, decode)
        from . import abkld as _k  # noqa: F401

        _, _, kstage = abkld._kld_modules()
        todo = []
        for arm_name, (arm, env, directory) in arms.items():
            if not kstage.missing_windows(directory, manifest):
                self.log(f"{name}/{arm_name}: cache complete ({directory.name})")
                continue
            shards = abkld.REF_SHARDS if arm_name == "ref" else 1
            for k in range(shards):
                key = f"{'dec-' if steps else ''}{arm_name}-{k}of{shards}"
                argv = abkld.capture_argv(
                    self,
                    arm_name,
                    arm,
                    {kk: v for kk, v in env.items() if kk != "KLD_MODE"},
                    directory,
                    f"{k}/{shards}",
                    steps,
                )
                todo.append((key, argv))
        infra = []
        for key, argv in todo:  # one after another: each owns the GPU for its capture
            if self.over_budget():
                return self.stage_result(
                    name,
                    [],
                    [],
                    {},
                    [
                        "the GPU budget (--budget-min) was used up before the reference captures finished"
                    ],
                )
            rec = self.submit_raw(
                f"k.{key}",
                argv,
                timeout_min=abkld.TIMEOUT_MIN,
                mem_gb=queue.mem_gb(self.entry, self.a.models_dir, self.long_ctx),
                out_name=f"k.{key}.jsonl",
            )
            self.gpu_s += rec["gpu_s"] if not rec.get("counted") else 0.0
            rec["counted"] = True
            self.jobs.append(rec["job"])
            if not rec["complete"] or rec["rc"] != 0:
                infra.append(
                    f"capture {key}: job {rec['job']} {rec['state']} rc={rec['rc']}: {rec.get('tail', '')[-300:]}"
                )
                break
        nums = {
            "cache": {n: d.name for n, (_a, _e, d) in arms.items()},
            "corpus_sha": manifest["corpus_sha"],
            "mode": f"decode (T=1, {steps} teacher-forced steps)"
            if steps
            else "prefill",
        }
        if infra:
            return self.stage_result(name, [], infra, nums)
        try:
            result = abkld.analyze(
                {n: d for n, (_a, _e, d) in arms.items()},
                steps,
                any_tokenizer=abkld.other_tokenizer(self.model_dir),
            )
        except RuntimeError as exc:
            return self.stage_result(name, [], [str(exc)], nums)
        nums.update(abkld.numbers_of(result))
        return self.stage_result(name, result["reasons"], [], nums)

    def stage_kld_ref(self) -> dict:
        return self.kld_ref_stage(False)

    def stage_kld_ref_decode(self) -> dict:
        return self.kld_ref_stage(True)

    def stage_kld(self) -> dict:
        cell = "ab_kld"
        fail, infra = self.hard([cell], ("base", "cand"), timing=False)
        if fail or infra:
            return self.stage_result("kld", fail, infra, {})
        b, c = self.capture("base", cell), self.capture("cand", cell)
        if b is None or c is None:
            return self.stage_result(
                "kld", [], ["the base or candidate score capture is missing"], {}
            )
        bad, metrics = ab.compare_logprobs(b, c, self.cells[cell].params)
        wins: dict[str, Any] = {}
        for m in metrics:
            w, _, what = (
                m["name"].rpartition("_mean_")
                if "_mean_" in m["name"]
                else (m["name"].rsplit("_top1", 1)[0], "", "top1")
            )
            wins.setdefault(w, {"name": w})[
                {"kld": "kld", "abs_dlogprob": "dlp"}.get(what, "top1")
            ] = m["value"]
        from . import contid

        try:  # the continuous identity measures (first divergence, max |dlogprob|, KLD per token) of the same captures, reported next to the verdict
            cont = contid.compare_windows(b, c)
        except (ValueError, KeyError, TypeError):
            cont = None
        return self.stage_result(
            "kld",
            bad,
            [],
            {
                "windows": list(wins.values()),
                "continuous": cont,
                "note": "KL(base || cand); yv's fp32 reference arm is not ported",
            },
        )
