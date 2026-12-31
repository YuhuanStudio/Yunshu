"""One capture job of the quality gate: a hooked server for one arm, the request groups of its paths, the records on disk.

    python -m kldcap.qrun --arm NAME --model DIR --tree TREE --out DIR --server A|C|ref [--paths plain,rows,...] [--mode M] [--variants id,...]
                          [--env K=V ...] [--python PY] [--shard k/n]

``--server A`` serves plain / rows / chunk and ``B`` long / spec (draft off, APC off); ``C`` serves apc (APC on); ``ref`` serves the reference arm
(dense fp32 attention, exact fp32 GatedDeltaNet recurrence, every window cold in one piece). The job exits nonzero at the first request that
does not leave its record (fail closed). Records already on disk are not captured again.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import qask, qauth, qbusy, qhand, qlevel, qlong, qplan, qswitches, ran

HERE = Path(__file__).resolve().parent

SETTINGS_A = {
    "YUNSHU_DRAFT": "off",
    "YUNSHU_APC_DISK": "0",
    "YUNSHU_APC_MEMORY_GB": "0",
    "YUNSHU_NEXT_TURN_PREFILL": "off",
    "YUNSHU_CONSOLE": "0",
    "YUNSHU_AUTH_DISABLED": "1",
}
SETTINGS_C = {**SETTINGS_A, "YUNSHU_APC_MEMORY_GB": "8"}
SETTINGS_B = SETTINGS_A
SETTINGS_D = SETTINGS_C  # apclong: RAM-tier restore of a long prefix
SETTINGS_E = {
    **SETTINGS_C,
    "YUNSHU_APC_DISK": "1",
}  # apcssd: the seeds persist, a restarted server hits them on the SSD tier
OWN_HOME = (
    "D",
    "E",
    "I",
    "J",
)  # servers that keep a HOME under --out (checkpoints are tens of GiB at most): never the internal disk
HOME_HEADROOM = 16 * 2**30  # room a cell's checkpoints need above the APC disk reserve
APC_RESERVE_PCT = 10.0  # YUNSHU_CACHE_RESERVE_PCT's default: the engine refuses writes that leave less free


def _room(path: Path) -> int:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    du = shutil.disk_usage(probe)
    return du.free - int(du.total * APC_RESERVE_PCT / 100)


def _home_root(out: Path) -> Path:
    """The first root with room above the APC disk reserve: QG_HOME_ROOT, then --out, then the build volume.

    On a volume under the reserve every checkpoint write is skipped and the SSD cell misses (12-16: the default
    kld cache on Micron had 75 GiB free, under its ~93 GiB reserve, and every apcssd capture failed); a gate
    should not depend on the caller remembering an environment variable, and it fails closed when no root fits."""
    env = os.environ.get("QG_HOME_ROOT")
    from yunshu_verify import paths

    build = Path(os.environ.get("YV_BUILD_ROOT") or paths.BUILD_ROOT) / "qg-homes"
    roots = [Path(env)] if env else []
    roots += [out, build]
    for root in roots:
        try:
            if _room(root) >= HOME_HEADROOM:
                return root
        except OSError:
            continue
    raise SystemExit(
        "qrun: no volume has room above the APC disk reserve for the cell home: "
        + ", ".join(str(r) for r in roots)
    )


SETTINGS_REF = {
    **SETTINGS_A,
    "YUNSHU_PREFILL_ATTENTION": "stock",
    "YUNSHU_QSA_SPARSE_PREFILL": "0",
}
EXPECT = {  # request group -> the paths its records land in
    "plain": ("prefill", "decode"),
    "rows": ("rows",),
    "chunk": ("chunk",),
    "long": ("long_prefill", "long_decode"),
    "spec": ("spec",),
    "longspec": ("long_spec",),
    "apc": ("apc_prefill", "apc_decode"),
    "apclong": ("apc_long_prefill", "apc_long_decode"),
    "apcssd": ("apc_ssd_prefill", "apc_ssd_decode"),
    "ref": ("ref",),
    **qask.RECORDED,
    **qbusy.RECORDED,
    **qhand.RECORDED,
    **qlong.RECORDED,
}


def request_body(
    model: str, text: str, max_tokens: int, *, stream: bool = False
) -> dict:
    body = dict(model=model, prompt=text, max_tokens=max_tokens, temperature=0)
    if stream:
        body["stream"] = True
    return body


def ask(url: str, model: str, text: str, max_tokens: int) -> dict:
    body = request_body(model, text, max_tokens)
    req = urllib.request.Request(
        url + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", **qauth.HEADERS},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            reply = json.load(r)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"/v1/completions {exc.code}: {exc.read()[:300]!r}") from exc
    usage = reply.get("usage") or {}
    xy = reply.get("x_yunshu") or usage.get("x_yunshu") or {}
    return dict(
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        cached=int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        ),
        tier=(xy.get("cache") or {}).get("tier") or xy.get("cache_tier"),
        wall_s=round(time.perf_counter() - t0, 2),
    )


def give_up(url: str, model: str, text: str, when: str) -> bool:
    """A client that closes its stream: after the first text of the reply (``tokens``; the keep-alives a server sends while it computes a long
    prompt are none), or 0.25 s after sending, while its long prompt is computed (``prompt``). True when the reply was still open."""
    host = urllib.parse.urlsplit(url)
    con = http.client.HTTPConnection(host.hostname or "", host.port, timeout=600)
    body = request_body(model, text, 256, stream=True)
    try:
        con.request(
            "POST",
            "/v1/completions",
            json.dumps(body),
            {"Content-Type": "application/json", **qauth.HEADERS},
        )
        if when == "prompt":
            time.sleep(0.25)
            return True
        reply = con.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"/v1/completions {reply.status}")
        for line in reply:
            if line.startswith(b"data:") and b"[DONE]" not in line:
                choices = json.loads(line[5:]).get("choices") or [{}]
                if choices[0].get("text"):
                    return True
        return False
    finally:
        con.close()


def outputs(out: Path, variants: list[str], group) -> list[Path]:
    return [
        out / v / p / f"{r.wid}.npz"
        for v in variants
        for p in EXPECT[group.name]
        for r in group.reqs
        if not r.seed
        and (r.record_prefill or not p.endswith("prefill"))
        and (len(r.forced) > 1 or not p.endswith("_decode"))
    ]


def long_cell_check(out: Path, group, results: list[dict]) -> None:
    """Fail closed: a long APC cell must have restored >= MIN_RESTORED tokens (``apcssd``: from the SSD tier), or it scored nothing it names.
    What every request restored is kept in ``_cells.json`` for the judge (merged over the phases of a restarted server)."""
    bad = [
        r
        for r in results
        if r["cached"] < qplan.MIN_RESTORED
        or (group.name == "apcssd" and r.get("tier") != "ssd")
    ]
    if bad:
        raise RuntimeError(
            f"{group.name}: restored below {qplan.MIN_RESTORED} tokens or not from the SSD tier: {bad}"
        )
    note_cells(out, group.name, results)


def note_cells(
    out: Path, kind: str, results: list[dict], shared: list[int] | None = None
) -> None:
    f = out / "_cells.json"
    cells = json.loads(f.read_text()) if f.is_file() else {}
    for i, r in enumerate(results):
        # the short suite asks for one window twice: once as the next turn, once again
        key = f"{r['wid']}:{kind}" if kind.startswith("short") else r["wid"]
        cells[key] = dict(kind=kind, cached=r["cached"], tier=r.get("tier"))
        if shared:
            cells[key]["shared"] = shared[i]
    f.write_text(json.dumps(cells))


def fill_cache(srv, out: Path) -> None:
    """Before the busy server scores anything: requests with texts of their own until checkpoints leave the memory. Stops the capture when they do not."""
    engaged = out / "_engage.json"
    for n, text in enumerate(qbusy.fills(), 1):
        ask(srv.url, srv.model_id, text, 1)
        got = json.loads(engaged.read_text()) if engaged.is_file() else {}
        if got.get("ram_evictions", 0) >= 3:
            print(json.dumps(dict(filled=n, evicted=got["ram_evictions"])), flush=True)
            return
    raise RuntimeError(
        f"short: {qbusy.FILLS} long texts evicted no checkpoint: the busy server's cache is not small enough"
    )


def run_group(srv, out: Path, group, variants: list[str], log: list) -> None:
    want = outputs(out, variants, group)
    if want and all(p.is_file() for p in want):
        return
    plan = out / "_plan.json"
    tmp = out / "_plan.json.tmp"
    tmp.write_text(json.dumps(group.doc()))
    tmp.rename(plan)
    results: list[dict] = [{}] * len(group.reqs)
    errors: list[str] = []

    def one(i, r):
        try:
            results[i] = dict(
                wid=r.wid, **ask(srv.url, srv.model_id, r.text, r.max_tokens)
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{r.wid}: {exc}")

    leaving = qbusy.given_up(group)

    def leave():
        try:
            give_up(srv.url, srv.model_id, *leaving)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"the request to give up: {exc}")

    if group.concurrent:
        ts = [
            threading.Thread(target=one, args=(i, r)) for i, r in enumerate(group.reqs)
        ]
        if leaving is not None:
            ts.append(threading.Thread(target=leave))
        [t.start() for t in ts]
        [t.join() for t in ts]
    else:
        for i, r in enumerate(group.reqs):
            one(i, r)
    if errors:
        raise RuntimeError(
            "; ".join(errors) + "\nthe server's last lines:\n" + srv.tail()
        )
    log.extend(results)
    if group.name in qplan.APC_LONG and not group.reqs[0].seed:
        long_cell_check(out, group, results)
    if group.name in (*qask.GROUPS["H"], *qbusy.GROUPS) and not group.reqs[0].seed:
        note_cells(out, group.name, results)
    if group.name in ("handserve", "handadopt", "handdisk"):
        note_cells(out, group.name, results, [qhand.shared(r) for r in group.reqs])
    time.sleep(0.0 if group.name == "handseed" else 0.05)
    missing = [str(p.relative_to(out)) for p in want if not p.is_file()]
    if missing:
        raise RuntimeError(
            f"the capture hooks wrote no record for {missing[:4]} (group {group.name}; results {results})"
        )
    print(
        json.dumps(
            dict(group=group.name, wids=[r.wid for r in group.reqs], results=results)
        ),
        flush=True,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tree", required=True)
    p.add_argument("--python")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--server",
        choices=[
            "A",
            "B",
            "C",
            "D",
            "E",
            "ref",
            *qask.SETTINGS,
            qbusy.SERVER,
            qhand.SERVER,
            qlong.SERVER,
        ],
        required=True,
    )
    p.add_argument("--paths", default="")
    p.add_argument("--mode", default="base")
    p.add_argument("--variants", default="id")
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--shard", default="0/1")
    p.add_argument("--level", choices=qlevel.LEVELS, default="change")
    p.add_argument(
        "--texts",
        action="store_true",
        help="the forty long texts too on the long cache server (D)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="pilot: only the first N request groups of each path",
    )
    p.add_argument(
        "--summary", help="file the job's result line goes to (gpuq's {out})"
    )
    a = p.parse_args(argv)

    from yunshu_verify.target import Server

    from . import capture, qplan

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    variants = a.variants.split(",")
    arch = capture.detect_arch(a.model, decode=True)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(capture.tokenizer_dir(a.model))
    rows, _ = qplan.corpus()
    k, n = (int(x) for x in a.shard.split("/"))
    groups: list = []
    kinds: list[str] = []
    if a.server in (*qask.SETTINGS, qbusy.SERVER):
        # a chain of turns: a rerun that skipped the finished ones would restore nothing
        for old in ("id", "_cells.json"):
            shutil.rmtree(out / old, ignore_errors=True)
            (out / old).unlink(missing_ok=True)
        conversations, _ = qask.corpus()
        kinds = list(qask.GROUPS.get(a.server, qbusy.GROUPS))
        groups = (
            qbusy.build(tok, conversations)
            if a.server == qbusy.SERVER
            else qask.build(tok, conversations, a.server)
        )
    elif a.server == qlong.SERVER:
        kinds = list(qlong.GROUPS)
        groups = qlong.build(tok)
    elif a.server == qhand.SERVER:
        for old in ("id", "_cells.json", "_ran.json"):
            shutil.rmtree(out / old, ignore_errors=True)
            (out / old).unlink(missing_ok=True)
        kinds = list(qhand.GROUPS)
        plan = qhand.phases(tok, rows)
        groups = [g for x in plan for g in x.groups]
    elif a.server == "ref":
        groups = qplan.shard(qplan.reference_group(tok, rows), k, n)
    else:
        kinds = [x for x in a.paths.split(",") if x] or list(qplan.GROUPS[a.server])
        for kind in kinds:
            if kind not in qplan.GROUPS[a.server]:
                raise SystemExit(f"path {kind} is not served by server {a.server}")
            built = qlevel.build(tok, rows, kind, a.level)
            if a.texts and kind in qplan.APC_LONG:
                built += qlong.behind_a_restore(tok, kind)
            groups += (
                built[: a.limit * (2 if kind == "apc" else 1)] if a.limit else built
            )
    settings = {
        "A": SETTINGS_A,
        "B": SETTINGS_B,
        "C": SETTINGS_C,
        "D": SETTINGS_D,
        "E": SETTINGS_E,
        **qask.SETTINGS,
        qbusy.SERVER: qbusy.SETTINGS,
        qlong.SERVER: SETTINGS_A,
        qhand.SERVER: {},  # each phase has its own
        "ref": SETTINGS_REF,
    }[a.server]
    asked = dict(kv.split("=", 1) for kv in a.env if kv.startswith("YUNSHU_"))
    env = {
        kk: vv
        for kk, vv in (kv.split("=", 1) for kv in a.env)
        if not kk.startswith("YUNSHU_")
    }
    py = a.python or sys.executable
    argv_srv = [
        py,
        str(HERE / "qhooks.py"),
        "serve",
        "ref" if a.server == "ref" else a.arm,
        arch,
        a.mode,
        a.variants,
        "serve",
        "-m",
        a.model,
        "--host",
        "127.0.0.1",
    ]
    tree = Path(a.tree)
    from yunshu_verify import paths

    proc_env = {
        "QG_DIR": str(out),
        "QG_SWITCH_SALT": qswitches.salt(paths.KLD_CACHE / "qgate"),
        "QG_TREE": str(tree),
        "PYTHONPATH": f"{tree / 'python'}:{tree}:{HERE.parent}",
        **env,
    }
    log: list = []
    if a.server in (
        *qask.SETTINGS,
        qbusy.SERVER,
    ):  # the counts of a failed capture before are not this one's
        (out / "_engage.json").unlink(missing_ok=True)
    if a.server == qbusy.SERVER:
        # its proof is what the whole load did: a run that skips the replies a failed one had scored would drop no row
        for v in variants:
            shutil.rmtree(out / v, ignore_errors=True)
    t0 = time.perf_counter()
    # QG_HOME_ROOT: a volume with room above the APC disk reserve (a full volume skips every checkpoint write and the SSD cell then misses)
    home_root = _home_root(out) if a.server in OWN_HOME else out
    home = (
        home_root / f"qg-home.{a.server}.{out.parent.name}"
        if a.server in OWN_HOME
        else None
    )
    if home is not None:
        shutil.rmtree(home, ignore_errors=True)
        home.mkdir(parents=True)

    def start(phase: int, settings: dict) -> Server:
        settings, private = qauth.lock(settings | asked)
        sets = [
            x for kk, vv in sorted(settings.items()) for x in ("--set", f"{kk}={vv}")
        ]
        srv = Server(
            Path(a.model),
            private,
            out / f"_server.{a.server}.{k}of{n}.{phase}.log",
            argv=[*argv_srv, *sets, "--port"],
            proc_env={**proc_env, "QG_PART": str(phase)},
            home=str(home) if home is not None else None,
        )
        srv.wait_ready()
        ask(srv.url, srv.model_id, "Say hi.", 4)
        (out / "_plan.json").unlink(missing_ok=True)
        return srv

    # an SSD-tier cell: the seeds run on a first server, which persists its checkpoints when it stops gracefully; the requests run on a
    # second server on the same HOME, whose RAM tier is empty, so the only hit is the SSD tier's (and its promotion)
    if a.server == qhand.SERVER:
        phases = plan
    elif a.server == "E":
        seeds = [g for g in groups if g.reqs[0].seed]
        phases = [
            qhand.Phase(settings, seeds, graceful=True),
            qhand.Phase(
                settings, [g for g in groups if not g.reqs[0].seed], fresh=False
            ),
        ]
    else:
        phases = [qhand.Phase(settings, groups)]
    loaded = 0.0
    try:
        for phase, part in enumerate(phases):
            if home is not None and part.fresh:
                shutil.rmtree(home, ignore_errors=True)
                home.mkdir(parents=True)
            t1 = time.perf_counter()
            srv = start(phase, part.settings)
            loaded = max(loaded, time.perf_counter() - t1)
            try:
                if a.server == qbusy.SERVER:
                    fill_cache(srv, out)
                for g in part.groups:
                    # from here to the next kind, the lines and counters the server runs are this kind's (the load probes' and the
                    # warm-up request's are not)
                    ran.ask(out, phase=g.name)
                    run_group(srv, out, g, variants, log)
                ran.ask(out, flush=True)
                time.sleep(part.settle)
            finally:
                srv.stop(graceful=part.graceful)
    finally:
        (out / "_plan.json").unlink(missing_ok=True)
        if home is not None:
            shutil.rmtree(home, ignore_errors=True)
    qauth.refuse_foreign(out, a.server)
    if a.server == qhand.SERVER:
        unreachable = qhand.entered(
            tree,
            ran.load(out / ran.FILE),
            json.loads((out / "_cells.json").read_text()),
        )
        if unreachable:
            print(unreachable, flush=True)
    else:
        unreachable = ""
    if a.server == "G":
        qask.reject_check(json.loads((out / "_engage.json").read_text()))
    if a.server == qbusy.SERVER:
        engaged = json.loads((out / "_engage.json").read_text())
        qbusy.busy_check(engaged, json.loads((out / "_cells.json").read_text()))
    if a.server == "H":
        qask.warm_check(json.loads((out / "_cells.json").read_text()))
    result = dict(
        job=os.environ.get("GPUQ_JOB_ID", ""),
        arm=a.arm,
        server=a.server,
        variants=variants,
        kinds=kinds,
        groups=len(groups),
        load_s=round(loaded, 1),
        wall_s=round(time.perf_counter() - t0, 1),
        requests=log,
        # the handover cell only: why no request could take a checkpoint over in place, empty when one did
        handover=unreachable,
    )
    (out / f"_done.{a.server}.{k}of{n}.json").write_text(json.dumps(result))
    if a.summary:
        Path(a.summary).write_text(
            json.dumps(dict(ok=True, wall_s=result["wall_s"])) + "\n"
        )
    print(json.dumps(dict(ok=True, wall_s=result["wall_s"], load_s=result["load_s"])))
    os.environ.pop("QG_DIR", None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
