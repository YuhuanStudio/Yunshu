"""The argument parser and dispatch of ``yunshu-verify``: every subcommand with its flags. The command bodies live in ``cli``
(looked up at call time, so a test can patch ``cli.cmd_x``)."""

from __future__ import annotations

import argparse
import sys
from typing import cast

from . import ab, nightly, paths
from . import cli as C  # noqa: N812


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="yunshu-verify", description=C.__doc__)
    ap.add_argument(
        "--parse-only",
        action="store_true",
        help="parse the command line with this tree's own parser and exit 0 / 2 without running anything: the planner checks every queued tool job with it",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser(
        "coverage",
        help="map every manifest item to a test or an exclusion; exit 1 on a problem",
    )
    c.add_argument("--json", action="store_true")
    c.add_argument(
        "--list",
        metavar="STATUS",
        choices=C.STATUS_ORDER,
        help="list the items with this status",
    )
    c.add_argument(
        "--init-baseline",
        action="store_true",
        help="create baseline.json (refused when it exists)",
    )
    c.add_argument(
        "--shrink-baseline",
        action="store_true",
        help="drop baseline entries that are mapped or gone",
    )
    c.set_defaults(fn=C.cmd_coverage)
    from .followups import cmd_followups

    fu = sub.add_parser(
        "followups",
        help="fallback and review ownership; fail on unlisted engaged kinds in a saved verdict",
    )
    fu.add_argument(
        "--verdict", help="saved A/B verdict.json to check for completeness"
    )
    fu.set_defaults(fn=cmd_followups)
    om = sub.add_parser(
        "optmatrix",
        help="the optimization engagement matrix: each path_matrix optimization on each path with its proof (served cell, unit test, or nothing)",
    )
    om.add_argument(
        "--gaps",
        action="store_true",
        help="only the engaged optimizations no served cell proves",
    )
    om.add_argument("--strict", action="store_true", help="exit 1 when there is a gap")
    om.set_defaults(fn=C.cmd_optmatrix)
    tr = sub.add_parser(
        "tiers",
        help="cells per verification cost tier and the models that can run them",
    )
    tr.set_defaults(fn=C.cmd_tiers)
    m = sub.add_parser(
        "manifest", help="print every manifest item (id, source, detail)"
    )
    m.set_defaults(fn=C.cmd_manifest)
    rp_ = sub.add_parser(
        "refactor-parity",
        help="every path the diff deletes has a PARITY.tsv row (deletion keeps function)",
    )
    rp_.add_argument(
        "--base",
        default="main",
        help="the base ref (default main); the diff is base...cand",
    )
    rp_.add_argument("--cand", default="HEAD")
    rp_.add_argument("--parity", default=str(paths.AUDIT_PARITY))
    rp_.add_argument(
        "--symbols",
        action="store_true",
        help="also require a row (path::qualname, or the whole file) for every function, class or method removed from a surviving python file; a body that reappears in the diff is a move",
    )
    rp_.set_defaults(fn=C.cmd_refactor_parity)
    s = sub.add_parser(
        "migrate-status",
        help="old tools' checks: how many the new system has taken over",
    )
    s.add_argument(
        "--table", action="store_true", help="print the migration table row by row"
    )
    s.set_defaults(fn=C.cmd_migrate_status)
    r = sub.add_parser(
        "run",
        help="run cells: the in-process ones, or a model's session on the helper Mac",
    )
    r.add_argument(
        "--tier", choices=("quick", "merge", "release", "nightly", "bringup")
    )
    r.add_argument(
        "--only", action="append", metavar="GLOB", help="cell id glob (repeatable)"
    )
    r.add_argument(
        "--cost",
        type=int,
        choices=(0, 1, 2),
        help="verification cost tier: only the cells whose declared cost is at most this (0 CPU in-process, 1 tiny checkpoint, 2 real model); a tiny:// model runs cost 1 at most anyway",
    )
    r.add_argument(
        "--model",
        metavar="ID",
        help="catalog model id: run its server session instead of the in-process cells",
    )
    r.add_argument(
        "--device",
        choices=("m3",),
        default="m3",
        help="where the model session runs (the helper Mac)",
    )
    r.add_argument(
        "--models-dir", help="local directory holding the checkpoint to sync"
    )
    r.add_argument(
        "--no-lock",
        action="store_true",
        help="skip the helper's job lock (only while a CPU-only job holds it and nothing else uses the helper's GPU)",
    )
    r.add_argument(
        "--results",
        metavar="DIR",
        help="result store root (default: YUNSHU_VERIFY_RESULTS or the P5Plus store)",
    )
    r.set_defaults(fn=C.cmd_run)
    se = sub.add_parser(
        "session",
        help="serve one catalog model and run all of its cells (what m3run and gpuq invoke)",
    )
    se.add_argument("--model", required=True)
    se.add_argument("--run-id", required=True)
    se.add_argument(
        "--tier", choices=("quick", "merge", "release", "nightly", "bringup")
    )
    se.add_argument("--only", action="append", metavar="GLOB")
    se.add_argument(
        "--cost",
        type=int,
        choices=(0, 1, 2),
        help="verification cost tier: only the cells whose declared cost is at most this (0 CPU in-process, 1 tiny checkpoint, 2 real model); a tiny:// model runs cost 1 at most anyway",
    )
    se.add_argument("--models-dir")
    se.add_argument(
        "--events",
        metavar="FILE",
        help="append events to FILE (what a GPU-queue job does) instead of printing them",
    )
    se.add_argument(
        "--skip-done",
        action="store_true",
        help="with --events: skip cells the file already has a result for (resume after a killed job)",
    )
    se.add_argument(
        "--record-golden",
        action="store_true",
        help="golden cells record the golden of this model where none exists (that run is INCONCLUSIVE)",
    )
    se.set_defaults(fn=C.cmd_session)
    g = sub.add_parser(
        "gpu",
        help="queue one model's session as one gpuq job, wait, and store the results",
    )
    g.add_argument("--model", required=True)
    g.add_argument(
        "--tier", choices=("quick", "merge", "release", "nightly", "bringup")
    )
    g.add_argument("--only", action="append", metavar="GLOB")
    g.add_argument(
        "--cost",
        type=int,
        choices=(0, 1, 2),
        help="verification cost tier: only the cells whose declared cost is at most this (0 CPU in-process, 1 tiny checkpoint, 2 real model); a tiny:// model runs cost 1 at most anyway",
    )
    g.add_argument("--priority", type=int, default=3)
    g.add_argument(
        "--device",
        choices=("auto", "m5", "m3"),
        default="auto",
        help="auto (default): the helper Mac when the model is on its allowlist and no selected cell claims timing / memory / golden numerics, else the M5 queue",
    )
    g.add_argument(
        "--label",
        help="gpuq job label prefix (the job is named <label>-<model>; gpuq refuses a duplicate active label), e.g. verify2-nightly",
    )
    g.add_argument(
        "--timing",
        action="store_true",
        help="queue with --quiet; a contended job makes its timing cells INCONCLUSIVE",
    )
    g.add_argument("--models-dir")
    g.add_argument("--results", metavar="DIR")
    g.add_argument(
        "--record-golden",
        action="store_true",
        help="golden cells record the golden of this model where none exists (that run is INCONCLUSIVE)",
    )
    g.add_argument(
        "--no-snapshot",
        action="store_true",
        help="run the session from this checkout instead of a frozen copy of HEAD",
    )
    g.set_defaults(fn=C.cmd_gpu)
    re_ = sub.add_parser(
        "refequiv",
        help="refactor equivalence: Metal dispatch trace + host overhead per round, base vs cand (decides whether speed pairs are needed)",
    )
    re_.add_argument("--base", required=True, help="git ref or checkout")
    re_.add_argument(
        "--cand", required=True, help="git ref or checkout (pinned to its commit)"
    )
    re_.add_argument("--model", required=True, help="catalog model id")
    re_.add_argument(
        "--mode",
        action="append",
        choices=("mtp", "dflash", "default", "plain"),
        help="default: mtp (drafter pinned), plus dflash when the model has the trait, else default (nothing pinned: the engine picks its default drafter, so a change of that choice is seen)",
    )
    re_.add_argument("--reps", type=int, default=12)
    re_.add_argument("--steps", type=int, default=24)
    re_.add_argument("--ctx", type=int, default=1024)
    re_.add_argument(
        "--prefill-nth",
        type=int,
        default=1,
        help="capture the n-th prefill step (2+ with --ctx above one step: a chunk with a non-empty KV)",
    )
    re_.add_argument("--base-env", action="append", default=[], metavar="K=V")
    re_.add_argument("--cand-env", action="append", default=[], metavar="K=V")
    re_.add_argument("--priority", type=int, default=2)
    re_.add_argument("--models-dir")
    re_.add_argument("--results")
    re_.add_argument(
        "--no-base-cache", action="store_true", help="measure the base live"
    )
    re_.set_defaults(fn=C.cmd_refequiv)
    ct_ = sub.add_parser(
        "contracts",
        help="the per-block performance contract: dispatches, GPU time, bytes and roofline share per model, checked against docs/reports/BLOCK_CONTRACTS.json",
    )
    ct_.add_argument(
        "--model",
        action="append",
        help="catalog model id (default: every contract row)",
    )
    ct_.add_argument(
        "--tree",
        default="main",
        help="git ref or checkout to measure (pinned to its commit)",
    )
    ct_.add_argument(
        "--write",
        action="store_true",
        help="re-baseline the file from this capture (say why in the commit)",
    )
    ct_.add_argument(
        "--harvest",
        action="store_true",
        help="read the captures of a pinned commit that finished jobs already wrote (<results>/contracts/<commit>/), submit nothing",
    )
    ct_.add_argument("--priority", type=int, default=-1)
    ct_.add_argument("--models-dir")
    ct_.add_argument("--results")
    ct_.set_defaults(fn=C.cmd_contracts)
    bl_ = sub.add_parser(
        "blocks",
        help="per-block contract captures (attention / mixer / MLP / norm / head / sampler per model): one gpuq job per model writes raw dumps under <results>/blocks/<commit>/",
    )
    bl_.add_argument(
        "--model", action="append", help="catalog model id (default: every plan)"
    )
    bl_.add_argument(
        "--tree",
        default="main",
        help="git ref or checkout to measure (pinned to its commit)",
    )
    bl_.add_argument("--priority", type=int, default=3)
    bl_.add_argument(
        "--check",
        action="store_true",
        help="submit nothing: attribute the captures of --commit and check them against python/yunshu_verify/block_contracts.json",
    )
    bl_.add_argument(
        "--write",
        action="store_true",
        help="like --check, then re-baseline the contract file and docs/reports/BLOCK_ROOFLINE.md from the captures (say why in the commit)",
    )
    bl_.add_argument(
        "--run",
        action="store_true",
        help="the nightly / pre-merge cell: submit the captures not yet taken for --tree, wait, check the contract; exit 0 only when every planned cell holds",
    )
    bl_.add_argument(
        "--noise",
        action="store_true",
        help="submit nothing: the per-block GPU-time spread between the captures of --commit repetition 0 and 1 (the tolerance's evidence)",
    )
    bl_.add_argument(
        "--rep",
        type=int,
        default=0,
        help="capture repetition (1+ = a repeat of the same commit into <commit>-r<rep>, for --noise)",
    )
    bl_.add_argument(
        "--fresh",
        action="store_true",
        help="capture every cell again even when its dump exists",
    )
    bl_.add_argument(
        "--commit",
        help="captured commit (8 hex) under <results>/blocks/ (default: the newest)",
    )
    bl_.add_argument("--models-dir")
    bl_.add_argument("--results")
    bl_.set_defaults(fn=C.cmd_blocks)
    hp = sub.add_parser(
        "hol-probe",
        help="head-of-line probe: the longest stall of a streaming 27B decode while an image / TTS / rerank / ASR request runs (one gpuq job)",
    )
    hp.add_argument("--priority", type=int, default=-1)
    hp.add_argument("--models-dir")
    hp.add_argument("--results")
    hp.set_defaults(fn=C.cmd_hol_probe)
    ni = sub.add_parser(
        "nightly",
        help="the nightly tier over the catalog's nightly models, idle-gated, inside a GPU budget",
    )
    ni.add_argument("--budget-min", type=float, default=120)
    ni.add_argument("--priority", type=int, default=-1)
    ni.add_argument("--dry-run", action="store_true")
    ni.add_argument(
        "--day",
        choices=nightly.DAY_CHOICES,
        default="all",
        help="rotation: auto = today's weekday; a weekday = its models (untagged models run every night); all = every nightly model",
    )
    ni.add_argument(
        "--report",
        action="store_true",
        help="compare each nightly model's latest run with the previous one; exit 1 on a PASS cell that now fails",
    )
    ni.add_argument("--models-dir")
    ni.add_argument("--results", metavar="DIR")
    ni.set_defaults(fn=C.cmd_nightly)
    ca = sub.add_parser(
        "cold-ab",
        help="measure whether a session's prompt-cold TTFT equals a fresh process's first request (one gpuq job)",
    )
    ca.add_argument("--model", required=True)
    ca.add_argument("--reps", type=int, default=3)
    ca.add_argument("--priority", type=int, default=3)
    ca.add_argument("--timeout-min", type=float, default=15)
    ca.add_argument("--models-dir")
    ca.add_argument("--results", metavar="DIR")
    ca.set_defaults(fn=C.cmd_cold_ab)
    cw = sub.add_parser("cold-ab-worker", help="the queue job of cold-ab")
    cw.add_argument("--model", required=True)
    cw.add_argument("--run-id", required=True)
    cw.add_argument("--events", required=True)
    cw.add_argument("--reps", type=int, default=3)
    cw.add_argument("--models-dir")
    cw.set_defaults(fn=C.cmd_cold_ab_worker)
    qu_ = sub.add_parser(
        "quality",
        help="the quality gate: per-token KLD / regret / top-1 against a high-precision reference on every serving path, paired block bootstrap against the base; PASS / FAIL / INCONCLUSIVE",
    )
    qu_.add_argument(
        "model", help="checkpoint directory (or its name under the model roots)"
    )
    qu_.add_argument(
        "--base", default="main", help="git ref or checkout (default main)"
    )
    qu_.add_argument("--cand", default="HEAD", help="git ref or checkout directory")
    qu_.add_argument(
        "--cand-mode",
        default="base",
        help="an engine patch applied to the candidate's server (scripts/kldcap/qhooks.py MODES), for a candidate that is a patch of the base",
    )
    qu_.add_argument(
        "--cand-env",
        action="append",
        default=[],
        help="K=V server setting of the candidate (repeatable)",
    )
    qu_.add_argument(
        "--calibrate",
        action="store_true",
        help="capture the neutral arithmetic variants of the base and check that the verdict rule holds on this model",
    )
    qu_.add_argument(
        "--controls",
        action="store_true",
        help="positive and negative controls (runs --calibrate first): the detection power of the gate",
    )
    qu_.add_argument(
        "--paths",
        default="",
        help="capture only these paths (`short`: the short conversations alone; pilots; a verdict then is INCONCLUSIVE for the others)",
    )
    qu_.add_argument(
        "--skip-short",
        action="store_true",
        help="leave the short conversations out: fewer capture jobs, and the verdict is that of the main paths (refused with --level release)",
    )
    qu_.add_argument(
        "--no-wait",
        action="store_true",
        help="submit the missing capture jobs and exit 3 (rerun the same command when they are done)",
    )
    qu_.add_argument("--boot", type=int, default=1000, help="bootstrap resamples")
    qu_.add_argument(
        "--mem-gb",
        type=float,
        default=0.0,
        help=(
            "ceiling for every capture job, not a floor: each cell declares what it measured on this checkpoint "
            "times a margin (default when given: the file-size estimate)"
        ),
    )
    qu_.add_argument(
        "--timeout", type=float, default=20.0, help="minutes per capture job"
    )
    qu_.add_argument("--priority", type=int, default=1)
    qu_.add_argument(
        "--level",
        choices=("change", "release"),
        default="change",
        help="release: enough decode tokens to hold every single decode path to 10 %% KLD / 1 point instead of 25 %% / 2 (about 15 GPU minutes per arm on Qwen4-35B-A3B), and the comparison with the long-term anchor is required",
    )
    qu_.add_argument(
        "--env",
        action="append",
        default=[],
        help="K=V server setting of every arm, the reference included (repeatable): where the weights live, not what is measured",
    )
    qu_.add_argument(
        "--neutral",
        default="",
        help="with --calibrate / --controls: only these neutral arms (comma-separated)",
    )
    qu_.add_argument(
        "--covered-elsewhere",
        action="append",
        default=[],
        metavar="FUNCTION=TEST",
        help="a changed function the gate's requests cannot reach and the candidate's test file that exercises it (repeatable; the file must mention the function; stored with the verdict)",
    )
    qu_.add_argument(
        "--label",
        default="quality",
        help="prefix of the gpuq labels of the capture jobs (it must contain 'quality': the job records are found by it)",
    )
    qu_.set_defaults(fn=C.cmd_quality)
    ab_ = sub.add_parser(
        "ab",
        help="candidate against base: paired rounds, one load per arm per round, one verdict (replaces `yv ab`)",
    )
    ab_.add_argument(
        "--base",
        required=True,
        help="git ref or checkout directory, or merge-base (the branch point of the candidate and main; the sha it picked is printed)",
    )
    ab_.add_argument("--cand", required=True, help="git ref or checkout directory")
    ab_.add_argument(
        "--model", required=True, help="catalog model id or checkpoint directory"
    )
    ab_.add_argument(
        "--suite",
        help=f"{sorted(ab.SUITES)} or a comma list of {sorted(ab.STAGES)}",
    )
    ab_.add_argument("--quick", action="store_true", help="suite quick")
    ab_.add_argument(
        "--no-ref-cache",
        action="store_true",
        help="always run the base arm (default: its deterministic captures come from the reference cache when one exists for this checkpoint, base commit and device class)",
    )
    ab_.add_argument(
        "--no-base-reuse",
        action="store_true",
        help="always run every base cell (default: a base cell already measured with the same checkpoint, base tree, runtime, device class, cell parameters, settings and round is not run again: its stored result is used and the run prints 'base reused from <run>')",
    )
    ab_.add_argument(
        "--base-reuse-h",
        type=float,
        default=24.0,
        help="how long a stored base TIMING result stays valid (hours); deterministic captures do not expire",
    )
    ab_.add_argument(
        "--chunk-min",
        type=float,
        help="stop this invocation before queueing a job once it used this many GPU minutes (exit 75, no verdict): the finished jobs are kept and the same command resumes, so a multi-hour run is a chain of bounded chunks",
    )
    ab_.add_argument("--label", required=True, help="names the run directory")
    ab_.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="K=V",
        help="server setting, both arms",
    )
    ab_.add_argument(
        "--cand-env",
        action="append",
        default=[],
        metavar="K=V",
        help="server setting, candidate only",
    )
    ab_.add_argument(
        "--base-env",
        action="append",
        default=[],
        metavar="K=V",
        help="server setting, base only",
    )
    ab_.add_argument(
        "--reps",
        type=int,
        help="paired rounds of the timing stages (default 4, minimum 4: fewer cannot reach significance)",
    )
    ab_.add_argument(
        "--speed-tol", type=float, help="percent regression tolerance (default 2)"
    )
    ab_.add_argument(
        "--ctx",
        help="TTFT sizes in tokens, e.g. 1024,8192 (default 1024,8192,32768: the plan carries a long cell)",
    )
    ab_.add_argument(
        "--device",
        choices=("m5", "m3", "auto"),
        default="auto",
        help="auto (default): m3 when the run is allowed there (smoke / identity / apc only, an allowlisted tiny checkpoint), else the M5 queue; m5: always the queue. m3: run the correctness stages (smoke, identity, apc) of an allowlisted tiny checkpoint on the helper Mac through m3run, both arms in one job (refused for timing stages, other models, --engaged); auto: m3 when allowed, else the M5 queue",
    )
    ab_.add_argument(
        "--short",
        action="store_true",
        help="the cheaper short-only speed plan (no 32K ttft / decode cells); the verdict is labelled 'short-only' (an explicit --ctx without a 32K+ size is too)",
    )
    ab_.add_argument(
        "--long-pairs",
        type=int,
        default=0,
        help="pairs of every long (32K+) TTFT cell: the public bar needs 10 (a developer run takes 4-5; a 128K cold prefill is minutes)",
    )
    ab_.add_argument(
        "--conc-streams",
        help="conc stage: simultaneous stream counts, e.g. 1,2,4,8 (default 1,2)",
    )
    ab_.add_argument(
        "--followup-drift-ok",
        action="store_true",
        help="turn-2 digests may differ between base and cand when the token counts are equal (the follow-up resumes from the reply's decode KV); spec on/off stays strict",
    )
    for flag, doc in (
        (
            "--input-change-ok",
            "items whose prompt token count differs between base and cand (a deliberate tokenization change) are listed instead of failing identity",
        ),
        (
            "--arith-change-ok",
            "base != cand digests (a kernel change that alters arithmetic) are listed, and the run then REQUIRES kld_ref and kld_ref_decode to pass",
        ),
        (
            "--spec-mode-change-ok",
            "base and cand engage different speculative modes on purpose: cand spec on == off is checked strictly, base vs cand digests are skipped",
        ),
    ):
        ab_.add_argument(flag, action="store_true", help=doc)
    ab_.add_argument(
        "--engaged",
        action="append",
        default=[],
        metavar="SPEC",
        help="smoke must see the candidate path: log:REGEX | spec:MODE (a suite with a timing stage needs this, a single speculative mode named by the changed files, or --engaged-na)",
    )
    ab_.add_argument(
        "--engaged-stage",
        choices=("speed", "conc"),
        metavar="STAGE",
        help="judge the --engaged log:REGEX items on this stage's own candidate server logs instead of the round-0 smoke log (a multi-row feature prints only when rows run together: conc); fails closed when the stage did not run",
    )
    ab_.add_argument(
        "--engaged-na",
        metavar="REASON",
        dest="engaged_na",
        help="the change is not behind an engaged path (a kernel on every path, a scheduler): says why no --engaged check applies; refused without a reason",
    )
    ab_.add_argument(
        "--mmlu-n",
        type=int,
        dest="mmlu_n",
        help="quality: paired MMLU-Pro items (default 200; 300 for quality-think)",
    )
    ab_.add_argument(
        "--quality-thinking",
        action="store_true",
        help="quality: thinking-mode MMLU-Pro with 16K-token replies",
    )
    ab_.add_argument(
        "--probe-ms-tol",
        type=float,
        dest="probe_ms_tol",
        help="probe: ms/round tolerance in percent (default 3)",
    )
    ab_.add_argument(
        "--refactor",
        action="store_true",
        help="run refactor equivalence first (automatic for a candidate commit whose subject starts 'refactor' or that carries 'Lossless: yes')",
    )
    ab_.add_argument(
        "--no-refequiv", action="store_true", help="skip the refactor equivalence gate"
    )
    ab_.add_argument(
        "--allow-underpowered",
        action="store_true",
        help="run paired-speed cells the history says cannot reach significance instead of refusing the submit (M30)",
    )
    ab_.add_argument(
        "--drop-underpowered",
        action="store_true",
        help="skip the paired-speed cells whose recorded MDE for this model is above the tolerance (M30)",
    )
    ab_.add_argument(
        "--no-layerdiff",
        action="store_true",
        help="do not localize the first diverging layer after an identity FAIL (M33)",
    )
    ab_.add_argument(
        "--no-spec-off",
        action="store_true",
        help="skip the candidate spec-off arm (spec on == off)",
    )
    ab_.add_argument(
        "--base-not-ancestor-ok",
        action="store_true",
        help="run although the base has commits the candidate lacks",
    )
    ab_.add_argument("--priority", type=int, default=3)
    ab_.add_argument(
        "--budget-min",
        type=float,
        help="stop queueing rounds after this many GPU minutes (the verdict is then INCONCLUSIVE)",
    )
    ab_.add_argument(
        "--detach",
        action="store_true",
        help="return at once; follow with ab-status / ab-wait",
    )
    ab_.add_argument("--models-dir")
    ab_.add_argument("--results", metavar="DIR")
    ab_.add_argument(
        "--no-snapshot",
        action="store_true",
        help="run the harness from this checkout instead of a frozen copy of HEAD",
    )
    ab_.set_defaults(fn=C.cmd_ab)
    aw = sub.add_parser("ab-worker", help="the queue job of one A/B round")
    aw.add_argument("--spec")
    aw.add_argument(
        "--spec-m3",
        metavar="REL",
        help="the spec file at $M3_MODELS/REL (m3run quotes the command, so the helper's variable cannot be written in it)",
    )
    aw.add_argument("--events")
    aw.add_argument(
        "--stdout-events",
        action="store_true",
        help="print events as VERIFY-EVENT lines (the helper-Mac lane of `ab --device m3`)",
    )
    aw.add_argument(
        "--expand-env",
        action="store_true",
        help="expand ${VAR} placeholders of the spec from the environment (the helper lane's tree and model paths)",
    )
    aw.set_defaults(fn=C.cmd_ab_worker)
    pw = sub.add_parser(
        "speed-pairs-worker", help="the queue job of the paired speed stage of ab"
    )
    pw.add_argument("--spec", required=True)
    pw.add_argument("--events")
    pw.add_argument(
        "--check",
        action="store_true",
        help="validate the spec (workload kinds) and exit 0 / 2 without loading a model: the planner runs it in the harness tree before queueing",
    )
    pw.set_defaults(fn=C.cmd_speed_pairs_worker)
    ao = sub.add_parser(
        "ab-orphans",
        help="A/B runs whose orchestrator died before a verdict (jobs may still be in gpuq); --resume NAME relaunches one",
    )
    ao.add_argument("--resume", metavar="NAME")
    ao.add_argument("--results", metavar="DIR")
    ao.set_defaults(fn=C.cmd_ab_orphans)
    for name, fn_, doc in (
        ("ab-status", C.cmd_ab_status, "state of an A/B run"),
        (
            "ab-wait",
            C.cmd_ab_wait,
            "block until an A/B run has a verdict (exit code = the verdict's)",
        ),
    ):
        q = sub.add_parser(name, help=doc)
        q.add_argument("run", help="run directory or name")
        q.set_defaults(fn=fn_)
    rp = sub.add_parser(
        "ab-reprioritize", help="move a live A/B run's queued jobs to another priority"
    )
    rp.add_argument("run")
    rp.add_argument("priority", type=int)
    rp.set_defaults(fn=C.cmd_ab_reprioritize)
    pf = sub.add_parser(
        "preflight",
        help="changed python modules without a unit test between two commits (CPU only; runs no tests)",
    )
    pf.add_argument("--base", required=True)
    pf.add_argument("--cand", required=True)
    pf.set_defaults(fn=C.cmd_preflight)
    gt = sub.add_parser(
        "gate",
        help="release gate through gpuq with per-stage persistence (rerun skips stages that passed on this commit)",
    )
    gt.add_argument("--fresh", action="store_true", help="rerun every stage")
    gt.add_argument(
        "--stages",
        default="install,serve-27b,families,agent-sessions,long,soak-mmlu,soak-realistic",
    )
    gt.add_argument("--priority", type=int, default=0)
    gt.add_argument(
        "--ref", help="verify this pinned commit instead of the current tree"
    )
    gt.add_argument(
        "--label-prefix",
        default=None,
        help="gpuq job owner prefix (default: VERIFY_LABEL_PREFIX, GPUQ_OWNER, then infra)",
    )
    gt.add_argument("--root", help="isolated gate install/cache root")
    gt.add_argument(
        "--cell-timeout-min",
        type=float,
        help="hard timeout for gate.sh jobs (not the long suite); use measured runtimes",
    )
    gt.add_argument(
        "--waive",
        action="append",
        default=[],
        metavar="STAGE=REASON",
        help="do not run or judge this stage for this commit (repeatable; needs --waived-by; recorded in the run and the verdict)",
    )
    gt.add_argument("--waived-by", default="", help="who grants the --waive")
    gt.set_defaults(fn=C.cmd_gate)
    rl = sub.add_parser(
        "release",
        help="the release tier as one resumable plan: the five focus models' release-tier sessions and the gate's serve-27b / soak stages; --dry-run lists jobs, GPU minutes and memory",
    )
    rl.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan (jobs, estimated GPU minutes, memory, focus coverage) and run nothing",
    )
    rl.add_argument(
        "--models",
        choices=("focus", "all"),
        default="focus",
        help="focus: the models MS-136 names; all: every M5 catalog model with release cells",
    )
    rl.add_argument(
        "--retry-failed",
        action="store_true",
        help="rerun jobs that failed on this tree (default: they stay failed, passed ones are skipped)",
    )
    rl.add_argument(
        "--waive",
        action="append",
        default=[],
        metavar="JOB=REASON",
        help="do not run this job of the plan for this commit and go on (repeatable; needs --waived-by; listed with the verdict)",
    )
    rl.add_argument("--waived-by", default="", help="who grants the --waive")
    rl.add_argument("--priority", type=int, default=0)
    rl.add_argument("--label", default="rel", help="gpuq job label prefix")
    rl.add_argument("--models-dir")
    rl.add_argument("--results", metavar="DIR")
    rl.set_defaults(fn=C.cmd_release)
    pr = sub.add_parser(
        "probe",
        help="a candidate-only probe script as one gpuq job (console, toolparse, lane_bandwidth, qwen4_mtp, searchrank, telemetry, telemetry-tiny, client_compat)",
    )
    pr.add_argument(
        "name",
        choices=(
            "console",
            "toolparse",
            "lane_bandwidth",
            "qwen4_mtp",
            "searchrank",
            "telemetry",
            "telemetry-tiny",
            "client_compat",
        ),
    )
    pr.add_argument("--cand", default="HEAD", help="git ref or checkout directory")
    pr.add_argument(
        "--model",
        help="checkpoint directory (not needed for qwen4_mtp, telemetry-tiny, client_compat)",
    )
    pr.add_argument("--priority", type=int, default=3)
    pr.add_argument("--results", metavar="DIR")
    pr.set_defaults(fn=C.cmd_probe)
    cp = sub.add_parser(
        "compare",
        help="one fullcmp competitor batch (B1, B2, B4) as ONE gpuq job running fullcmp_run.py --inline; PASS only when the audit and every planned record hold",
    )
    cp.add_argument("--batch", required=True, choices=("B1", "B2", "B4"))
    cp.add_argument(
        "--manifest", help="expected-cell manifest (default: the fullcmp-1103 manifest)"
    )
    cp.add_argument("--priority", type=int, default=1)
    cp.add_argument("--results", metavar="DIR")
    cp.set_defaults(fn=C.cmd_compare)
    ms = sub.add_parser(
        "m3sweep",
        help="correctness sweep on the helper Mac: one m3run session per key of the committed ref (replaces scripts/dev/m3sweep)",
    )
    ms.add_argument(
        "--commit",
        default="HEAD",
        help="the commit to sweep (a clean worktree of it runs on the helper)",
    )
    ms.add_argument(
        "--only",
        action="append",
        help="plan key(s), comma list or repeated (default: all 14)",
    )
    ms.add_argument(
        "--dry-run",
        action="store_true",
        help="print each key's local argv and checkpoints; run nothing",
    )
    ms.add_argument("--results", metavar="DIR")
    ms.set_defaults(fn=C.cmd_m3sweep)
    ru = sub.add_parser("runs", help="recent runs and their verdicts")
    ru.add_argument("--limit", type=int, default=10)
    ru.add_argument("--results", metavar="DIR")
    ru.set_defaults(fn=C.cmd_runs)
    co = sub.add_parser(
        "costs",
        help="GPU minutes of the day's gpuq jobs by gate kind and model: failed, cancelled, superseded, base re-measured",
    )
    co.add_argument("--day", help="MMDD prefix of the job ids")
    co.add_argument("--json", action="store_true")
    co.add_argument("--gpuq-dir")
    co.add_argument("--publish", action="store_true")
    co.add_argument("--idle", action="store_true")
    co.add_argument("--ledger", type=int, nargs="?", const=7, metavar="DAYS")
    co.add_argument("--causes", type=int, nargs="?", const=7, metavar="DAYS")
    co.set_defaults(
        fn=lambda a: __import__("yunshu_verify.costs", fromlist=["main"]).main(
            a.raw_argv
        )
    )
    im = sub.add_parser(
        "impact",
        help="which catalog models a change between two commits can affect (the GPU gates run only on those)",
    )
    im.add_argument("--base", required=True)
    im.add_argument("--cand", required=True)
    im.set_defaults(fn=C.cmd_impact)
    tr = sub.add_parser(
        "train",
        help="merge-train gate: N READY branches into one integration head, one impact-selected gate set, bisect on failure",
    )
    tr.add_argument("--base", default="main")
    tr.add_argument("--branch", action="append", required=True)
    tr.add_argument("--models-dir")
    tr.add_argument(
        "--models",
        action="append",
        help="gate on these catalog models instead of the standard set (still only when the change can affect them)",
    )
    tr.add_argument(
        "--dry-run",
        action="store_true",
        help="build the head and print the gate set; run nothing",
    )
    tr.add_argument(
        "--m3",
        action="store_true",
        help="gate lane: one full unit-suite run on the helper Mac for the whole stack (m3run); drops the first breaking branch on failure",
    )
    tr.set_defaults(fn=C.cmd_train)
    ri = sub.add_parser("reindex", help="rebuild the sqlite index from the event files")
    ri.add_argument("--results", metavar="DIR")
    ri.set_defaults(fn=C.cmd_reindex)
    rc = sub.add_parser(
        "recalibrate-est",
        help="print each cell's declared est_s against the value recalibrated from stored runs; writes nothing",
    )
    rc.add_argument("--model", required=True)
    rc.add_argument("--results", metavar="DIR")
    rc.set_defaults(fn=C.cmd_recalibrate_est)
    a = ap.parse_args(argv)
    if a.parse_only:
        return 0
    from . import harness

    harness.enter_harness(
        a.cmd,
        bool(getattr(a, "no_snapshot", False)),
        list(sys.argv[1:] if argv is None else argv),
    )
    from .interpreter import require

    if require(
        a.cmd
        # the interpreter the queued jobs launch with must import the engine's dependencies
    ):
        return 2
    a.raw_argv = list(sys.argv[2:] if argv is None else argv[1:])
    return cast("int", a.fn(a))
