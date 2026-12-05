"""Identity, apc and spec-equivalence stages of ``abrun.Runner`` (a mixin: it uses the runner's rounds, captures and verdict helpers)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from . import ab
from .abhost import StageHost
from .abplan import declared_drafter
from .abstages import strip_annotations
from .executors._wire import spec_sum


class IdentityStages(StageHost):
    def stage_identity(self) -> dict:
        return self.identity_stage("identity")

    def known_spec_gap(self, name: str) -> dict | None:
        """A catalog ``spec_gap`` while the candidate engaged no drafter: the stage names the gap (INCONCLUSIVE), it proves nothing."""
        gap = self.entry.get("spec_gap")
        _, cm = self.arm_mode("cand")
        if not gap or cm not in (None, "off"):
            return None
        return self.stage_result(
            name,
            [],
            [],
            {"spec_gap": gap},
            [
                f"known gap {gap}: the candidate engaged {cm!r}, so this stage tested no speculation (not a pass)"
            ],
        )

    def stage_gspec_identity(self) -> dict:
        return self.known_spec_gap("gspec_identity") or self.identity_stage(
            "gspec_identity"
        )

    def identity_stage(self, name: str) -> dict:
        cells = list(ab.STAGES[name]["cells"])
        gspec = name in ab.GSPEC_STAGES
        fail, infra = self.hard(cells, ("base", "cand"), timing=False)
        nums: dict = {}
        inc: list[str] = []
        if fail or infra:
            return self.stage_result(name, fail, infra, nums)
        caps = {c: (self.capture("base", c), self.capture("cand", c)) for c in cells}
        if any(b is None or c is None for b, c in caps.values()):
            return self.stage_result(
                name, [], ["the base or candidate capture file is missing"], nums
            )
        _, bm = self.arm_mode("base")
        _, cm = self.arm_mode("cand")
        nums["engaged_spec_mode"] = {"base": bm, "cand": cm}
        mode_change = bool(getattr(self.a, "spec_mode_change_ok", False))
        if mode_change:
            if None in (bm, cm) or bm == cm:
                fail.append(
                    f"--spec-mode-change-ok: the modes must differ and both be known (base {bm!r}, cand {cm!r})"
                )
            nums["spec_mode_change"] = (
                f"spec_mode_change_ok: base {bm!r} -> cand {cm!r}; base vs cand digests are not compared"
            )
        elif bm != cm and not gspec:
            fail.append(
                f"base engaged {bm!r} but cand engaged {cm!r}: pass --spec-mode-change-ok when the change is deliberate"
            )
        drift_ok = bool(getattr(self.a, "followup_drift_ok", False))
        arith_ok = bool(getattr(self.a, "arith_change_ok", False))
        cmp_ = self.compare_cells(
            cells,
            caps,
            None if mode_change else fail,
            "base != cand",
            strict=False,
            followup_drift_ok=drift_ok,
            input_change_ok=bool(getattr(self.a, "input_change_ok", False)),
            arith_change_ok=arith_ok,
        )
        if cmp_["input_changed"]:
            nums["input_changed"] = cmp_["input_changed"]
        if cmp_["arith_changed"]:
            nums["arith_changed"] = {
                "cells": cmp_["arith_changed"],
                "note": "arith_change_ok: digests differ, excused only if kld_ref and kld_ref_decode pass",
            }
        if drift_ok:  # printed in the verdict so the allowance is never silent
            nums["followup_allowance"] = (
                f"followup_drift_ok: turn2 digest differences with equal token counts are excused (cells excused: {len(cmp_['followup_drift'])})"
            )
            if cmp_["followup_drift"]:
                nums["followup_drift"] = cmp_["followup_drift"]
        nums["base_vs_cand"] = {
            k: cmp_[k] for k in ("compared", "mismatches", "max_abs_dlp", "drift")
        }
        if gspec:  # the drafter must have drafted and accepted, not only been labelled
            nums.setdefault("spec", {})["cand"] = self.spec_check(
                cells,
                True,
                lambda c: {
                    n: it.get("spec")
                    for n, it in cast("dict[str, Any]", caps[c][1]).items()
                },
                fail,
            )
        if not gspec and cm not in (None, "off") and not mode_change:
            # an engaged drafter must have drafted in the cell: otherwise spec on == spec off compared plain rows
            for c in cells:
                f, n = ab.spec_cell_gate(
                    {
                        k: it.get("spec")
                        for k, it in cast("dict[str, Any]", caps[c][1]).items()
                    },
                    spec_on=True,
                    tiny=self.is_tiny(),
                    na_reason=self.no_draft_reason(),
                )
                nums.setdefault("spec", {}).setdefault("cand", {})[c] = (
                    {"all items": n} if n else {}
                )
                fail += [f"{c}: {x}" for x in f]
        declared = declared_drafter(self.entry, dict(self.env, **self.cand_env))
        if (self.spec_off or mode_change) and cm not in (None, "off"):
            ok, om = self.arm_mode("candoff")
            f2, i2 = self.hard(cells, ("candoff",), timing=False)
            offs = {c: self.capture("candoff", c) for c in cells}
            if f2 or i2 or any(o is None for o in offs.values()) or not ok:
                infra.append(
                    f"the spec-off arm did not run ({'; '.join(f2 + i2) or 'no capture'})"
                )
            else:
                if om != "off":
                    fail.append(f"the spec-off arm engaged {om!r}, expected 'off'")
                if not gspec:
                    for c in cells:
                        f, _n = ab.spec_cell_gate(
                            {
                                n: it.get("spec")
                                for n, it in cast("dict[str, Any]", offs[c]).items()
                            },
                            spec_on=False,
                        )
                        fail += [f"candoff {c}: {x}" for x in f]
                if gspec:
                    nums.setdefault("spec", {})["candoff"] = self.spec_check(
                        cells,
                        False,
                        lambda c: {
                            n: it.get("spec")
                            for n, it in cast("dict[str, Any]", offs[c]).items()
                        },
                        fail,
                    )
                nums["spec_on_vs_off"] = self.compare_cells(
                    cells,
                    {c: (offs[c], caps[c][1]) for c in cells},
                    fail,
                    "spec on != spec off",
                    strict=True,
                    names=("spec_off", "cand"),
                )
        elif mode_change:
            # A deliberate drop to spec off (MTP calibration: base mtp -> cand off) leaves no speculation to turn off: that half of the stage is N/A with its reason, never a FAIL (a FAIL means a
            # defect; run a12b-qwen3.5-0.8b compared 10 items with 0 mismatches and still read FAIL). The base-vs-cand comparison above is unchanged.
            nums["spec_on_vs_off"] = (
                f"not applicable: the candidate engaged {cm!r} by --spec-mode-change-ok (no speculation to turn off; base {bm!r} -> cand {cm!r})"
            )
        elif self.spec_off and declared:
            # a configured drafter that never engaged is a broken spec-on arm, not a case with nothing to compare
            fail.append(
                f"the candidate declares a drafter ({declared}) but engaged {cm!r}: spec on was not tested"
            )
        elif gspec:
            fail.append(
                f"the spec stage needs an engaged drafter but the candidate engaged {cm!r}: give the model a catalog cand_env or pass --cand-env"
            )
        elif self.spec_off and cm is None:
            inc.append("the candidate logged no engaged speculative mode")
        elif self.spec_off:
            nums["spec_on_vs_off"] = (
                f"not applicable: the candidate engaged {cm!r} (no speculation to turn off)"
            )
        return self.stage_result(name, fail, infra, nums, inc)

    def is_tiny(self) -> bool:
        """A random-weight tiny tier (catalog trait ``tiny``): its speculative head accepts nothing."""
        return "tiny" in (self.entry.get("traits") or ())

    def no_draft_reason(self) -> str | None:
        """Never-drafted is not applicable only when the catalog says the model has no drafter (``no_draft``) AND the checkpoint on disk
        proves it: no MTP head tensors and no matching DFlash drafter in the models dir / HF cache. A drafter that appeared later and stopped
        drafting is a failure, not a trait; evidence that cannot be gathered is no evidence."""
        if "no_draft" not in (self.entry.get("traits") or ()):
            return None
        try:
            from yunshu_engine import mtp_checkpoint, spec_select

            cfg = json.loads((Path(self.model_dir) / "config.json").read_text())
            md = getattr(self.a, "models_dir", None)
            if mtp_checkpoint.ships_mtp_tensors(
                str(self.model_dir)
            ) or spec_select.find_dflash_drafter(cfg, Path(md) if md else None):
                return None
        except Exception:  # noqa: BLE001 - unreadable evidence fails closed
            return None
        return ab.no_draft_reason

    def spec_check(self, cells, spec_on: bool, counts_of, fail: list[str]) -> dict:
        """The speculation counters of one arm, gated per cell (a failure names its cell when there are several)."""
        out = {}
        for c in cells:
            f, out[c] = ab.spec_gate(
                counts_of(c),
                spec_on=spec_on,
                expect=ab.prompt_names(self.cells[c].params),
                tiny=self.is_tiny(),
                na_reason=self.no_draft_reason(),
            )
            fail += [f"{c}: {x}" if len(cells) > 1 else x for x in f]
        return out

    def speed_counts(self, cell: str) -> dict:
        """The cand arm's counters per prompt, summed over every usable round's cell result."""
        tot: dict = {}
        for e in self.events("cell", timing=True, arm="cand", cell=cell):
            for n, v in (
                strip_annotations(e.get("probes_json") or {}).get("spec") or {}
            ).items():
                tot[n] = spec_sum(tot.get(n, spec_sum()), v)
        return tot

    def compare_cells(
        self, cells, pairs, fail, label, *, strict, names=("base", "cand"), **kw
    ) -> dict:
        """Digest comparison of every cell's two captures, merged: items, mismatches (cell-prefixed when several), worst drift.
        ``fail`` None records the numbers without failing (a deliberate spec-mode change)."""
        tot: dict[str, Any] = {
            "compared": 0,
            "mismatches": [],
            "max_abs_dlp": 0.0,
            "drift": 0,
            "input_changed": [],
            "arith_changed": [],
            "followup_drift": [],
        }
        for c in cells:
            r = ab.compare_digests(
                *pairs[c], strict=strict, a_name=names[0], b_name=names[1], **kw
            )
            tot["compared"] += r["compared"]
            tot["mismatches"] += [
                f"{c}: {m}" if len(cells) > 1 else m for m in r["mismatches"]
            ]
            tot["max_abs_dlp"] = max(tot["max_abs_dlp"], r["max_abs_dlp"])
            tot["drift"] += len(r["drift"])
            for k in ("input_changed", "arith_changed", "followup_drift"):
                tot[k] += list(r.get(k) or [])
            if not r["ok"] and not r["mismatches"]:
                tot["mismatches"].append(f"{c}: nothing compared")
        if fail is not None and (tot["mismatches"] or not tot["compared"]):
            fail.append(f"{label}: {tot['mismatches'][:3]}")
        return tot

    def stage_apc(self) -> dict:
        cell = "apc_hit_equals_cold"
        fail, infra = self.hard(
            list(ab.STAGES["apc"]["cells"]), ("cand",), timing=False
        )
        evs = self.events("cell", timing=False, arm="cand", cell=cell)
        nums = {
            "hits": (
                (evs[-1].get("probes_json") or {}).get("cached_tokens") if evs else None
            )
        }
        inc = [
            f"cand {cell}: {'; '.join(e.get('reasons') or [])[:300]}"
            for e in evs
            if e["status"] == "INCONCLUSIVE"
        ]
        return self.stage_result("apc", fail, infra, nums, inc)
