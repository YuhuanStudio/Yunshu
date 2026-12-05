"""Shared helpers of test_verify_ab.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import abrun, queue  # noqa: E402

MODEL = "qwen3.5-9b-mlx-4bit"

# -- the run with a scripted queue ------------------------------------------------------------------------------------------
GSPEC_CAPTURES = (
    "ab_gspec_identity",
    "ab_gspec_concurrent_identity",
    *(f"ab_gspec_rows_{n}" for n in (2, 8, 16, 32)),
)


class FakeGq:
    """submit() plays the job: the events (and capture files) the arm sessions of that round would have written."""

    def __init__(self, script, *, contended=(), paused=(), incomplete=()):
        self.script, self.contended, self.paused, self.incomplete = (
            script,
            set(contended),
            set(paused),
            set(incomplete),
        )
        self.submits: list[dict] = []
        self.flags: dict[str, tuple[bool, bool]] = {}

    def submit(self, label, argv, **kw):
        if "speed-pairs-worker" in argv:
            return self.submit_pairs(label, argv, **kw)
        if "--spec" not in argv:
            return self.submit_raw(label, argv, **kw)
        spec = json.loads(Path(argv[argv.index("--spec") + 1]).read_text())
        n = len(self.submits)
        self.submits.append({"label": label, "spec": spec, "kw": kw})
        jid = f"job{n}"
        self.flags[jid] = (n in self.contended, n in self.paused)
        ev = Path(kw["out"])
        rows = []
        cap = Path(spec["capture_dir"])
        cap.mkdir(parents=True, exist_ok=True)
        rnd = spec["round"]
        for arm in spec["arms"]:
            name = arm["name"]
            mode = self.script.get("mode", {}).get(
                name, "mtp" if name != "candoff" else "off"
            )
            tag = {"arm": name, "round": rnd}
            variant = f"{name}.r{rnd}"
            for cid in arm["cells"]:
                status, reasons = self.script.get("status", {}).get(
                    (name, cid), ("PASS", [])
                )
                rows.append(
                    {
                        "t": "cell",
                        "run_id": spec["run_id"],
                        "cell_id": cid,
                        "session_id": "s",
                        "model": spec["model"],
                        "variant": variant,
                        "status": status,
                        "wall_s": 1.0,
                        "probes_json": (
                            self.script["probes"](name, cid, rnd)
                            if "probes" in self.script
                            else (
                                self.script.get("evidence")
                                or (lambda n, c: PROBE_OK if c == "ab_probe" else {})
                            )(name, cid)
                        ),
                        "reasons": reasons,
                        **tag,
                    }
                )
                if cid in ("ab_identity", "ab_kld", "ab_needle", *GSPEC_CAPTURES):
                    (cap / f"{name}.{cid}.json").write_text(
                        json.dumps(self.script["capture"](name, cid))
                    )
                for m in self.script.get("metrics", lambda *a: [])(name, cid, rnd, n):
                    rows.append(
                        {
                            "t": "metric",
                            "run_id": spec["run_id"],
                            "cell_id": cid,
                            "kind": "timing",
                            **m,
                            **tag,
                        }
                    )
            rows.append({"t": "arm", "engaged_spec_mode": mode, **tag})
        if n not in self.incomplete:
            rows.append({"t": "complete", "complete": True, "run_id": spec["run_id"]})
        with ev.open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return jid

    def submit_pairs(self, label, argv, **kw):
        """The paired speed job: one result event (the script's rows), then complete unless the job is scripted incomplete."""
        n = len(self.submits)
        spec = json.loads(Path(argv[argv.index("--spec") + 1]).read_text())
        self.submits.append({"label": label, "spec": spec, "kw": kw})
        jid = f"job{n}"
        self.flags[jid] = (n in self.contended, n in self.paused)
        res = self.script.get("pairs") or {"verdict": "PASS", "why": [], "rows": []}
        rows = [{"t": "result", "resident": spec["resident"], **res}]
        # M6: a quiet machine unless the script says otherwise (own tests: test_verify_canary.py)
        if spec.get("canary"):
            quiet = {"matmul_ms": 2.5, "copy_gbps": 480.0}
            pre, post = self.script.get("canary", (quiet, quiet))
            rows = [
                {"t": "canary", "phase": "pre", **pre},
                *rows,
                {"t": "canary", "phase": "post", **post},
            ]
        if n not in self.incomplete:
            rows.append({"t": "complete", "complete": True, "run_id": spec["run_id"]})
        Path(kw["out"]).write_text("".join(json.dumps(r) + "\n" for r in rows))
        # the candidate server's own log of this stage (the real worker writes one per start)
        if self.script.get("stage_log") is not None and spec.get("log_stage"):
            log_dir = Path(spec["log_dir"])
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / f"{spec['run_id']}_{spec['log_stage']}_cand_1.log").write_text(
                self.script["stage_log"]
            )
        return jid

    def submit_raw(self, label, argv, **kw):
        """A paired_eval job: it writes its arm's scored items under PAIRED_OUT, `n` of them, `wrong` of which are wrong."""
        n = len(self.submits)
        self.submits.append({"label": label, "argv": argv, "kw": kw})
        jid = f"job{n}"
        self.flags[jid] = (False, False)
        env = dict(
            a.split("=", 1)
            for a in argv[1:]
            if "=" in a and a.split("=", 1)[0].startswith("PAIRED_")
        )
        arm = argv[argv.index("--arm") + 1]
        want = int(argv[argv.index("--mmlu-n") + 1])
        f = Path(env["PAIRED_OUT"]) / "mmlu_pro" / f"{arm}.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        wrong = self.script.get("quality_wrong", {}).get(arm, 0)
        with f.open("w") as fh:
            for i in range(want):
                fh.write(
                    json.dumps({"kind": "q", "id": f"q{i}", "correct": i >= wrong})
                    + "\n"
                )
        Path(kw["out"]).write_text("")
        return jid

    def wait(self, jid):
        cont, paused = self.flags[jid]
        if jid in getattr(self, "cancel", ()):
            return SimpleNamespace(
                id=jid,
                d={"id": jid, "state": "cancelled", "rc": None},
                state="cancelled",
                rc=None,
                contended=False,
            )
        d = {
            "id": jid,
            "state": "done",
            "rc": 0,
            "started": 1000.0,
            "ended": 1060.0,
            "pauses": [[1010.0, 1020.0]] if paused else [],
            "contended": cont,
        }
        return SimpleNamespace(id=jid, d=d, state="done", rc=0, contended=cont)

    def log_tail(self, jid, n=6):
        return "(log)"

    def reprioritize(self, jid, p):
        return True


GSPEC_PROMPTS = {
    "ab_gspec_identity": ("copy_code", "copy_zh", "facts_2k"),
    "ab_gspec_concurrent_identity": ("copy_code", "copy_zh", "copy_list", "facts_1k"),
}
for _n in (2, 8, 16, 32):  # the row-count cells: one prompt per row (the shipped names)
    _cell = next(
        c
        for c in __import__("yunshu_verify.spec", fromlist=["x"]).load_cells()
        if c.id == f"ab_gspec_rows_{_n}"
    )
    GSPEC_PROMPTS[_cell.id] = tuple(p["name"] for p in _cell.params["prompt"])


def spec_for(name, prompt):
    """Summed x_yunshu counters of one prompt: the spec-on arm drafted and accepted, the spec-off arm and base drafted nothing."""
    on = name == "cand"
    return {
        "responses": 1,
        "missing": 0,
        "mode": "ngram" if on else None,
        "drafted": 9 if on else 0,
        "accepted": 6 if on else 0,
    }


def digest_capture(drift=False, off=False, spec=spec_for):
    def cap(name, cid):
        if cid == "ab_kld":
            return {
                "w": [
                    {
                        "token_id": 1,
                        "logprob": -0.5,
                        "top_logprobs": [
                            {"token_id": 1, "logprob": -0.5},
                            {"token_id": 2, "logprob": -1.5},
                        ],
                    }
                ]
                * 5
            }
        tok = ["a", "b", "c"]
        if name.startswith("cand") and drift:
            tok = ["a", "X", "c"]
        item = {
            "digest": "".join(tok),
            "n": 3,
            "prompt_tokens": 10,
            "tokens": tok,
            "logprobs": [-1.0, -2.0, -3.0],
        }
        if (
            cid in GSPEC_PROMPTS
        ):  # every prompt of a gspec cell reports its own counters
            return {n: {**item, "spec": spec(name, n)} for n in GSPEC_PROMPTS[cid]}
        return {"p": {**item, "spec": spec(name, "p")}}

    return cap


def metrics(base_decode=80.0, cand_decode=80.0, jitter=(0.0, 0.0, 0.0), ttft=1.0):
    def m(name, cid, rnd, n):
        if cid in ("ab_speed_decode_long", "ab_gspec_speed_decode"):
            v = (base_decode if name == "base" else cand_decode) * (
                1 + jitter[rnd % 3] * (1 if name == "cand" else 0)
            )
            return [
                {
                    "name": "decode_tps_prose",
                    "value": v,
                    "unit": "tok/s",
                    "n": 2,
                    "noise": 0.0,
                }
            ]
        if cid == "ab_speed_ttft_long":
            return [
                {
                    "name": "ttft_cold_s",
                    "value": ttft,
                    "unit": "s",
                    "n": 2,
                    "noise": 0.0,
                    "ctx": 1000 + (n % 3),
                    "size": 70,
                }
            ]
        return []

    return m


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()

    def run(*a):
        return subprocess.run(
            ["git", *a], cwd=r, check=True, capture_output=True, text=True
        )

    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    (r / "f").write_text("1")
    run("add", "f")
    run("commit", "-qm", "one")
    (r / "f").write_text("2")
    run("commit", "-qam", "two")
    return r


def args(tmp_path, repo, **kw):
    d = dict(
        base="HEAD",
        cand=str(repo),
        model=MODEL,
        suite="smoke,probe,identity,apc,kld,speed_long",
        quick=False,
        label="t",
        env=[],
        cand_env=[],
        base_env=[],
        reps=3,
        speed_tol=None,
        ctx=None,
        no_spec_off=False,
        base_not_ancestor_ok=True,
        priority=3,
        budget_min=None,
        detach=False,
        models_dir=None,
        results=str(tmp_path / "res"),
        no_snapshot=True,
    )
    d.update(kw)
    return SimpleNamespace(**d)


_COVERAGE_REPORT: list = []
_MANIFEST: list = []
_REAL_EVALUATE_REPO = abrun.cov.evaluate_repo


def _repo_coverage_once(items):
    """The coverage report of the repository as it is (specs, exclusions, baseline): the same for every run_ab of a process, and about
    a second to compute (MS-157: it was a third of each ab test). ``items`` is the manifest the caller built."""
    if not _COVERAGE_REPORT:
        _COVERAGE_REPORT.append(_REAL_EVALUATE_REPO(items))
    return _COVERAGE_REPORT[0]


def run_ab(tmp_path, repo, monkeypatch, script, gq_kw=None, **kw):
    r = repo
    from yunshu_verify import manifest

    if not _MANIFEST:
        _MANIFEST.append(manifest.build())
    monkeypatch.setattr(manifest, "build", lambda: _MANIFEST[0])
    monkeypatch.setattr(abrun.cov, "evaluate_repo", _repo_coverage_once)
    a = args(
        tmp_path, repo, base=str(r), **kw
    )  # both arms the same checkout: the fake decides what each arm "measured"
    monkeypatch.setattr(abrun, "resolve_model_dir", lambda entry, dirs: tmp_path)
    monkeypatch.setattr(
        queue,
        "resolve_model_dir",
        lambda entry, dirs: tmp_path,
        # the gpuq memory reservation of an entry with no catalog mem_gb weighs its checkpoint: a host without the 7B must not fail the test
    )
    gq = FakeGq(script, **(gq_kw or {}))
    rn = abrun.Runner(a, gq=gq, log=lambda m: None, results=Path(a.results))
    code = rn.run()
    v = json.loads((rn.dir / "verdict.json").read_text())
    return code, v, gq, rn


def stage(v, name):
    return next(s for s in v["stages"] if s["name"] == name)


BASE_SCRIPT = {"capture": digest_capture()}

PROBE_OK = {"fmt": "driver", "ms_per_round": 10.0, "stage_lines": False, "n_dec": 1,
            "cells": [{"cell": "code@1:cold", "rounds": 10, "tpr": 7.0, "nodes": 8.0, "hist": None, "dec_tps": 80.0, "ttft_s": 1.0, "stages": {"turn": None, "fn": None}}]}  # fmt: skip
