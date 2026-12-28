#!/usr/bin/env python3
"""SPEC-154 negative controls, applied in memory; product files stay untouched.

Run this script through scripts/dev/cputest with an isolated HOME and
PYTHONPATH=python. Each subprocess must fail its behavioral test.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = "tests/unit/"
MUTANTS = {
    "target_kv_cutoff": (
        "br.BatchRunner",
        "_memory_wait",
        ">= TIP_REFERENCE_MIN_BYTES",
        ">= 0",
        BASE
        + "test_admission_reference_lean.py::test_auxiliary_state_does_not_force_the_reference_tail_below_the_kv_cutoff",
    ),
    "affordable_capture": (
        "rd.RoundDriver",
        "_reference_capture",
        "if size < min_bytes and not _affordable_headroom(",
        "if False and not _affordable_headroom(",
        BASE
        + "test_reference_review_154.py::test_small_tip_declines_when_host_cannot_pad",
    ),
    "flush_reservation": (
        "br.BatchRunner",
        "_estimate_job",
        'if not job.__dict__.get("_reference_tip_only"):',
        "if True:",
        BASE
        + "test_admission_reference_lean.py::test_automatic_tip_keeps_the_flush_reservation_until_its_layout_is_known",
    ),
    "standing_reservation": (
        "br.BatchRunner",
        "_flush_decode_cache",
        "if stand and owned:",
        "if False:",
        BASE
        + "test_followup_standing.py::test_standing_has_no_second_handover_charge[cutout]",
    ),
    "padding_before_first_token": (
        "rd.RoundDriver",
        "_reference_capture",
        "point = self._capture_point(row, end, caches)",
        "for c in caches:\n"
        "    if getattr(c, 'keys', None) is not None:\n"
        "        c.keys = _padded_rows(c.keys, REFERENCE_HEADROOM_TOKENS)\n"
        "        c.values = _padded_rows(c.values, REFERENCE_HEADROOM_TOKENS)\n"
        "point = self._capture_point(row, end, caches)",
        BASE
        + "test_reference_review_154.py::test_padding_really_occurs_after_slot_copy",
    ),
}

PLUGIN = """
import inspect
import textwrap
from yunshu_engine import batch_runner as br
from yunshu_engine.round_driver import driver as rd

def pytest_sessionstart(session):
    owner = {owner}
    original = getattr(owner, {method!r})
    source = textwrap.dedent(inspect.getsource(original))
    old, new = {old!r}, {new!r}
    if source.count(old) != 1:
        raise RuntimeError("mutation site not unique: " + {name!r})
    # Preserve the matched line's indentation for multiline replacements.
    pos = source.index(old)
    indent = source[source.rfind("\\n", 0, pos) + 1:pos]
    source = source.replace(old, new.replace("\\n", "\\n" + indent))
    namespace = dict(original.__globals__)
    exec(compile(source, "<SPEC-154:" + {name!r} + ">", "exec"), namespace)
    setattr(owner, {method!r}, namespace[{method!r}])
"""


def main():
    survived = []
    for name, (owner, method, old, new, test) in MUTANTS.items():
        with tempfile.TemporaryDirectory(prefix="review154-") as tmp:
            plugin = Path(tmp) / "review154_mutant.py"
            plugin.write_text(
                PLUGIN.format(
                    owner=owner,
                    method=method,
                    old=old,
                    new=new,
                    name=name,
                )
            )
            environ = dict(os.environ)
            environ["PYTHONPATH"] = os.pathsep.join((tmp, "python"))
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "-p",
                    "review154_mutant",
                    "--timeout",
                    "200",
                    test,
                ],
                env=environ,
                capture_output=True,
                text=True,
            )
        print(f"MUTANT {name}: exit={proc.returncode}", flush=True)
        print(proc.stdout, flush=True)
        # An import/plugin failure is not evidence that a behavioral test killed it.
        if proc.returncode != 1 or "1 failed" not in proc.stdout:
            survived.append(name)
            print(proc.stderr, flush=True)
    print("SURVIVED: " + (", ".join(survived) or "none"), flush=True)
    return bool(survived)


if __name__ == "__main__":
    raise SystemExit(main())
