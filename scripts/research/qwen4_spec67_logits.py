"""Teacher-forced comparison of the prefix-cache paths against a cold run (SPEC-67 deploy evidence; run under gpuq).

    qwen4_spec67_logits.py --model DIR --work DIR --deployed TREE --branch TREE --out F.json [--ctx 40960]

Every phase is one server (with ``scripts/kldcap/qhooks.py`` installed); every request is forced onto the cold run's own
reply and the log-probability of each next token is recorded, so phases are compared position by position and a greedy fork
says nothing. Phases:

- cold: prefix cache off, the reference;
- (a) deployed_copy / deployed_ref and (b) branch_copy / branch_ref: a prefill and an ordinary restore of it, with copied
  checkpoints and with reference checkpoints (end of the row's own buffers), on the deployed tree and on the branch;
- (c) warm: an adopted second turn while its tip's write is pending, a cancelled turn and that turn again; inflight (a RAM
  tier too small to hold the checkpoint): two requests served from the write in flight; restart: from the SSD files;
- (d) control: every saved checkpoint gets the recurrent states of the next one on its tokens.

A path record is within (a) when its mean |delta logprob| is at most 1.5x the largest of the deployed tree's restores (plus
0.001); the control must be above 3x that and above 0.05. Exit 1 when a path did not engage, (b) or (c) is outside (a), or
the control is not clearly apart.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import http.client
import json
import os
import shutil
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

FORCED = 96  # tokens of the cold reply every phase is forced onto
# the verify window widths the teacher cycles for a drafting row (qplan.SPEC_WIDTHS): the server keeps its MTP head, so the head
# cells are restored and used, and the oracle drafts the true continuation; without them a drafting row drifts off the forced tokens
SPEC_WIDTHS = [2, 3, 4, 6, 8]
PATHS = {
    "warm": (
        "apc_lookup_adopted",
        "apc_adopted_while_write_pending",
        "apc_reference_capture",
    ),
    "inflight": ("apc_lookup_served_inflight",),
}


def divergence(ref: dict, got: dict) -> dict:
    """``{"n", "mean", "max", "top1"}`` of two records of the same forced continuation: |delta logprob| of the true next token
    and the share of positions with the same most likely token."""
    pos, ia, ib = np.intersect1d(ref["pos"], got["pos"], return_indices=True)
    d = np.abs(ref["next_lp"][ia] - got["next_lp"][ib])
    d = d[np.isfinite(d)]
    if not len(d):
        return {"n": 0, "mean": float("inf"), "max": float("inf"), "top1": 0.0}
    same = (ref["ids"][ia][:, 0] == got["ids"][ib][:, 0]).mean()
    return {
        "n": int(len(pos)),
        "mean": float(d.mean()),
        "max": float(d.max()),
        "top1": float(same),
    }


def limit_of(deployed: list[dict]) -> float:
    """What a path may differ from cold by: 1.5x the worst ordinary restore of the deployed tree, plus 0.001."""
    return 1.5 * max(d["mean"] for d in deployed) + 0.001


def request(port: int, prompt: str, max_tokens: int, cancel_after: float = 0.0) -> dict:
    body = json.dumps(
        {
            "model": "m",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"status {resp.status}: {resp.read()[:300]!r}")
    text, usage, finished = "", None, False
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            finished = True
            break
        ev = json.loads(data)
        if "error" in ev:
            raise RuntimeError(f"stream error: {ev['error']}")
        text += (ev.get("choices") or [{}])[0].get("text") or ""
        usage = ev.get("usage") or usage
        if cancel_after and text:
            conn.close()
            return {"cancelled": True}
    conn.close()
    if not (finished and usage):
        raise RuntimeError("incomplete stream")
    return {
        "text": text,
        "wall": round(time.perf_counter() - t0, 2),
        "cached": int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        ),
    }


def counters(port: int) -> dict:
    status = json.load(
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/yunshu/status", timeout=30)
    )
    opt = status.get("optimizations") or {}
    return {k: (opt.get(k) or {}).get("count", 0) for k in opt}


def swap_states(root: str) -> int:
    """The control, one pair of files at a time: each checkpoint takes the recurrent states (``arrays`` entries) of the next
    longer checkpoint on its tokens; chain ends are deleted so restores land on the changed files. Returns arrays changed."""
    import mlx.core as mx
    from qwen4_spec67_paths import next_checkpoints

    paths = sorted(str(p) for p in Path(root).rglob("exact_*.safetensors"))
    files = {}
    for p in paths:
        _a, meta = mx.load(p, return_metadata=True)
        files[p] = [int(t) for t in meta["token_ids"].split(",")]
        del _a
    donors, ends = next_checkpoints(files)
    changed = 0
    for path in sorted(donors, key=lambda p: len(files[p])):
        arrays, meta = mx.load(path, return_metadata=True)
        donor, _m = mx.load(donors[path], return_metadata=True)
        states = [
            k[: -len("_kind")]
            for k, v in meta.items()
            if k.endswith("_kind") and v == "arrays"
        ]
        for p in states:
            for name in list(donor):
                if (
                    name.startswith(f"{p}_s")
                    and name in arrays
                    and arrays[name].shape == donor[name].shape
                ):
                    changed += int(not mx.array_equal(arrays[name], donor[name]).item())
                    arrays[name] = donor[name]
        mx.eval(list(arrays.values()))
        mx.save_safetensors(path, arrays, metadata=meta)
        del arrays, donor
        mx.clear_cache()
    for path in ends:
        os.remove(path)
    return changed


def stop(p, grace: float) -> None:
    os.killpg(p.pid, signal.SIGINT)
    with contextlib.suppress(Exception):
        p.wait(grace)
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(30)


def judge_cross(table: dict) -> list[str]:
    """``table``: phase.prompt -> divergence with ``cached``. A's own restore from the file is the yardstick; B and C must
    restore something and stay within it."""
    own = table["own.first"]
    out = [f"{k}: nothing restored" for k, v in table.items() if not v["cached"]]
    limit = limit_of([own])
    out += [
        f"{k}: mean {v['mean']:.4f} above A's own restore {limit:.4f}"
        for k, v in table.items()
        if k.startswith("cross.") and v["mean"] > limit
    ]
    return out


def cross(result: dict, server, fresh_home, env: dict, a) -> int:
    fresh_home()
    with server("write", a.branch, env, 180) as s:
        s.ask("first")
    for phase, names in (("cross", ("sib_b", "sib_c")), ("own", ("first",))):
        with server(
            phase, a.branch, env
        ) as s:  # a new server: the RAM tier is empty, A comes from the file
            for name in names:
                s.ask(name)

    def record(phase: str, key: str) -> dict:
        with np.load(result["phases"][phase][key]["record"]) as z:
            return {k: z[k] for k in ("pos", "next_lp", "ids")}

    table = {
        f"{phase}.{name}": {
            **divergence(record("cold", name), record(phase, name)),
            "cached": result["phases"][phase][name]["cached"],
        }
        for phase, names in (("cross", ("sib_b", "sib_c")), ("own", ("first",)))
        for name in names
    }
    result["table"] = table
    result["failures"] += judge_cross(table)
    print(
        json.dumps(
            {
                "failures": result["failures"],
                "table": {
                    k: (round(v["mean"], 5), round(v["max"], 3), v["cached"])
                    for k, v in table.items()
                },
            }
        ),
        flush=True,
    )
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 1 if result["failures"] else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--deployed", required=True)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--port", type=int, default=18996)
    ap.add_argument("--ctx", type=int, default=40960)
    ap.add_argument("--out", default="")
    # only: conversations B and C restore A's checkpoint from the SSD (the sparse-attention index must be A's rows only up
    # to the shared prefix, B-197), scored against their cold runs; the yardstick is A's own restore of the same file
    ap.add_argument("--cross-only", action="store_true")
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import apc_restart_probe as probe
    import prompt_len
    from qwen4_spec67_paths import document

    os.environ.update(
        YUNSHU_DEBUG_ROUTES="1",
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_CONSOLE="0",
        YUNSHU_NEXT_TURN_PREFILL="off",
        QH_HOOKS=str(Path(a.branch) / "scripts" / "kldcap"),
    )
    tok = prompt_len.load_tokenizer(a.model)

    def doc(marker: str, seed: int) -> str:
        return prompt_len.build_text(
            tok, document(marker, seed, a.ctx // 8), a.ctx - 64
        )

    # raw completions: the checkpoint ships no chat template (the server renders one itself), so the ids are exactly the text's
    def user(text):
        return text + "\n\n"

    def follow(base: str, reply: str, question: str):
        return base + reply + "\n\n" + question + "\n\n"

    def ids_of(prompt: str) -> list[int]:
        return [int(t) for t in tok.encode(prompt, add_special_tokens=False)]

    big, other = doc("Archive alpha.", 11), doc("Archive omega.", 12)
    ask = " Continue this archive with an original story of at least 200 words."
    prompts = {
        "first": user(big + ask + " (A)"),
        "sib_b": user(big + " Summarise the archive's themes in a long essay. (B)"),
        "sib_c": user(big + " Write a letter from one of its chroniclers. (C)"),
        "other": user(other + ask + " (O)"),
    }
    home = os.path.join(a.work, "home")
    result: dict = {"ctx": a.ctx, "failures": [], "phases": {}}
    forced: dict[str, list[int]] = {}
    base = {"YUNSHU_APC_REFERENCE_MIN_GB": "0.05"}
    copy_env = {
        "YUNSHU_APC_REFERENCE_MIN_GB": "1000000",
        "YUNSHU_APC_MEMORY_GB": "8",
        "YUNSHU_APC_DISK": "0",
    }
    ref_env = {
        **base,
        "YUNSHU_APC_MEMORY_GB": "8",
        "YUNSHU_APC_DISK": "1",
        "YUNSHU_APC_DISK_CHUNKS": "0",
    }
    small_env = {**ref_env, "YUNSHU_APC_MEMORY_GB": "0.5"}

    def write_plan(qdir: Path) -> None:
        reqs = []
        for name, prompt in prompts.items():
            if name not in forced:
                continue
            ids = ids_of(prompt)
            reqs.append(
                {
                    "wid": name,
                    "tail": ids[-24:],
                    "prompt_len": len(ids) - 8,
                    "forced": forced[name],
                    "ids": ids,
                    "spec_widths": SPEC_WIDTHS,
                }
            )
        tmp = (
            qdir / f"_plan.{threading.get_ident()}.tmp"
        )  # the server re-reads the plan whenever it changes
        tmp.write_text(json.dumps({"group": "plain", "reqs": reqs}))
        tmp.replace(qdir / "_plan.json")

    class Server:
        def __init__(self, phase: str, tree: str, env: dict):
            self.phase, self.qdir = phase, Path(a.work) / "qh" / phase
            self.qdir.mkdir(parents=True, exist_ok=True)
            write_plan(self.qdir)
            os.environ.update(
                env, PYTHONPATH=str(Path(tree) / "python"), QH_DIR=str(self.qdir)
            )
            self.p = probe.serve(
                a.model,
                a.port,
                home,
                os.path.join(a.work, f"{phase}.log"),
                launcher=str(here / "qwen4_spec67_launch.py"),
            )
            self.r: dict = {}
            result["phases"][phase] = self.r

        def ask(self, name: str, tag: str | None = None, **kw) -> dict:
            write_plan(self.qdir)
            out = request(a.port, prompts[name], FORCED + 16, **kw)
            if not out.get("cancelled"):
                rec = self.qdir / "id" / "decode" / f"{name}.npz"
                key = tag or name
                if name in forced and not rec.exists():
                    engaged = self.qdir / "_engage.json"
                    raise SystemExit(
                        f"{self.phase}.{key}: no teacher-forced record (hooks: {engaged.read_text() if engaged.exists() else None})"
                    )
                elif rec.exists():
                    kept = self.qdir / f"{key}.npz"
                    rec.rename(kept)
                    out["record"] = str(kept)
            self.r[tag or name] = out
            return out

        def close(self, grace: float = 60) -> None:
            with contextlib.suppress(Exception):
                self.r["_counters"] = counters(a.port)
            stop(self.p, grace)

    @contextlib.contextmanager
    def server(phase: str, tree: str, env: dict, grace: float = 60):
        s = Server(phase, tree, env)
        try:
            with probe.heartbeat(f"spec67 {phase}"):
                yield s
        finally:
            s.close(grace)

    def fresh_home() -> None:
        shutil.rmtree(home, ignore_errors=True)
        os.makedirs(home)

    fresh_home()
    off = {**base, "YUNSHU_APC_MEMORY_GB": "0", "YUNSHU_APC_DISK": "0"}
    # the reference: one unforced pass for the reply text, then the forced one
    with server("cold_text", a.branch, off) as s:
        for name in ("first", "sib_b", "sib_c", "other"):
            s.ask(name)
        texts = {n: s.r[n]["text"] for n in prompts}
        prompts["second"] = follow(
            prompts["other"],
            texts["other"],
            "Now retell it from a different narrator. (S)",
        )
        texts["second"] = s.ask("second")["text"]
        prompts["third"] = follow(
            prompts["second"],
            texts["second"],
            "Finally, write a reflective epilogue. (T)",
        )
        texts["third"] = s.ask("third")["text"]
    for name, text in texts.items():
        forced[name] = [int(t) for t in tok.encode(text, add_special_tokens=False)][
            :FORCED
        ]
    if any(len(f) < 32 for f in forced.values()):
        result["failures"].append(
            f"cold replies too short to score: { {n: len(f) for n, f in forced.items()} }"
        )
    with server("cold", a.branch, off) as s:
        for name in prompts:
            s.ask(name)
    if result[
        "failures"
    ]:  # teacher forcing did not record: nothing after this could be judged
        print(json.dumps({"failures": result["failures"]}), flush=True)
        return 1

    if a.cross_only:
        return cross(result, server, fresh_home, ref_env, a)

    for tree_name, tree in (("deployed", a.deployed), ("branch", a.branch)):
        for kind, env in (("copy", copy_env), ("ref", ref_env)):
            fresh_home()
            with server(f"{tree_name}_{kind}", tree, env) as s:
                for name in ("first", "other", "second", "third"):
                    s.ask(name, f"{name}_prefill")
                    s.ask(name, f"{name}_restore")

    fresh_home()
    with server("warm", a.branch, ref_env, 180) as s:
        s.ask("first")
        s.ask("other")
        s.ask("second")  # adopted while the first turn's write may still be pending
        s.ask("third", cancel_after=1.0)
        time.sleep(2)
        s.ask("third")
    saved = os.path.join(a.work, "ssd-copy")
    shutil.rmtree(saved, ignore_errors=True)
    shutil.copytree(home, saved)
    with server("restart", a.branch, ref_env) as s:
        for name in ("first", "second", "third"):
            s.ask(name)
    shutil.rmtree(home)
    shutil.copytree(saved, home)
    result["control_changed"] = swap_states(home)
    with server("control", a.branch, ref_env) as s:
        for name in ("first", "second", "third"):
            s.ask(name)

    fresh_home()
    with (
        server("inflight", a.branch, small_env, 180) as s,
        cf.ThreadPoolExecutor(2) as ex,
    ):
        s.ask("first")
        fb, fc = ex.submit(s.ask, "sib_b"), ex.submit(s.ask, "sib_c")
        fb.result(), fc.result()

    def record(phase: str, key: str) -> dict:
        with np.load(result["phases"][phase][key]["record"]) as z:
            return {k: z[k] for k in ("pos", "next_lp", "ids")}

    table = {}
    for phase, r in result["phases"].items():
        if phase in ("cold_text", "cold"):
            continue
        for key, got in r.items():
            if key.startswith("_") or "record" not in got:
                continue
            name = key.removesuffix("_prefill").removesuffix("_restore")
            table[f"{phase}.{key}"] = {
                **divergence(record("cold", name), record(phase, key)),
                "cached": got["cached"],
            }
    result["table"] = table
    deployed = [
        v for k, v in table.items() if k.startswith("deployed_") and v["cached"]
    ]
    if not deployed:
        result["failures"].append("the deployed tree restored nothing: no yardstick")
    else:
        limit = limit_of(deployed)
        result["limit"] = limit
        for k, v in table.items():
            phase = k.split(".")[0]
            if phase.startswith("branch_") or phase in ("warm", "restart", "inflight"):
                if v["mean"] > limit:
                    result["failures"].append(
                        f"{k}: mean {v['mean']:.4f} above the deployed restores' {limit:.4f}"
                    )
            elif phase == "control" and not (
                v["mean"] > max(3 * limit, 0.05) and v["cached"]
            ):
                result["failures"].append(
                    f"{k}: the wrong state does not stand apart (mean {v['mean']:.4f})"
                )
    for phase, names in PATHS.items():
        got = result["phases"][phase].get("_counters", {})
        missing = [n for n in names if not got.get(n)]
        if missing:
            result["failures"].append(f"{phase}: paths not engaged: {missing}")
    if not result["control_changed"]:
        result["failures"].append("control: no recurrent state was swapped")
    print(
        json.dumps(
            {
                "failures": result["failures"],
                "limit": result.get("limit"),
                "table": {
                    k: (
                        round(v["mean"], 5),
                        round(v["max"], 3),
                        round(v["top1"], 3),
                        v["n"],
                        v["cached"],
                    )
                    for k, v in table.items()
                },
                "control_changed": result["control_changed"],
            }
        ),
        flush=True,
    )
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
