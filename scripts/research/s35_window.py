"""SPEC-35: is serving everything in one engine worth it? Yunshu (one process) vs oMLX (one process) vs separate servers.

One gpuq job = one arm = private server(s) + the same cells. The cells are the S28 / S31 / S34 set (embedding 32 chunks,
rerank 20 pairs, ASR 10 s and 70 s, TTS 2 sentences, OCR on the S28 1080p screenshot) beside 1 and 2 Qwen4 victim decode
streams, measured with the S31 ``run_cell`` (8 s alone, >= 12 s of back-to-back aux calls, 4 s alone): Qwen4 tok/s kept, worst
decode gap, aux p50 / p95 latency. Fidelity: WER (ASR, against the spoken text), CER (OCR, against the screenshot text), cosine
and rank agreement against a reference dump (``--ref`` of the first arm run). Peak memory of the whole arm = the sum of the
phys footprint of every server process, sampled every 2 s (``mem_peak_gb`` in each record).

Arms (``--arm``):
  yunshu         one Yunshu process, the documented defaults (YUNSHU_AUX_SLICE_MS = 40)
  yunshu_ane     the same with YUNSHU_AUX_PLACEMENT=rerank=ane,embedding=ane (the documented best option for this case)
  omlx           one oMLX process (decode_fairness on, its default) with the same checkpoints as symlinks in one model dir
  separate       Yunshu main LLM (port A) + a second Yunshu process (port B) that serves only the aux models, with
                 YUNSHU_AUX_SLICE_MS=0 (a plain second server); nothing coordinates the two processes
A cell the arm cannot serve is recorded as {"supported": false, "why": "<source line>"}, never skipped silently.

  python s35_window.py --arm omlx --cells none,embed,rerank,asr10,asr70,tts,ocr --out o.jsonl --work DIR [--dry]
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import base64
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "python"))
from yunshu_verify import paths as host  # noqa: E402

# tiktoken / xgrammar for the Qwen4 tokenizer (see OVERLAY)
sys.path.append(str(host.BUILD_ROOT / "tmp/s35/ov"))

import s28_coexist as sc  # noqa: E402
import s31_native as sn  # noqa: E402
import s31_window as sw  # noqa: E402

PY = host.PYTHON
# tiktoken / xgrammar / tvm_ffi for the trust_remote_code model: a 28 MB overlay, the main venv stays untouched
OVERLAY = str(host.BUILD_ROOT / "tmp/s35/ov")
# oMLX's documented "audio" extra (misaki[en], for Kokoro TTS) only, as an overlay of the packages the oMLX venv lacks
OMLX_OVERLAY = str(host.BUILD_ROOT / "tmp/s35/ov-omlx")
OMLX_VENV = str(host.COMPETITORS / "venvs/omlx-0.7.4.dev1")
MODELS = host.MODELS_PRIMARY
QWEN4_DIR = MODELS / "mlx-community" / "Qwen4-35B-A3B-oQ4e-mtp"
OMLX_KEY = "local"
AUX = {
    "embed": "Qwen3-Embedding-0.6B",
    "rerank": "Qwen3-Reranker-0.6B",
    "asr": "Qwen3-ASR-1.7B-bf16",
    "tts": "Kokoro-82M-bf16",
    "ocr": "GLM-OCR-bf16",
}
SPEECH = (
    "Please remind me that the quarterly review starts at nine tomorrow, and send the summary "
    "to the whole team before lunch."
)
TTS_TEXT = "The quarterly review starts at nine tomorrow. Please send the summary to the whole team before lunch."
ALL_CELLS = ["none", "embed", "rerank", "asr10", "asr70", "tts", "ocr"]
# modalities an arm cannot serve: cell kind -> (arm, why with the source line)
UNSUPPORTED: dict[tuple[str, str], str] = {}


# ── pure helpers (CPU unit-tested) ────────────────────────────────────────────


def arm_servers(arm: str, port: int, work: Path) -> list[dict]:
    """The server processes an arm starts: name, port, argv, env additions. The main LLM server is always first."""
    if arm in ("yunshu", "yunshu_ane"):
        sets = ["YUNSHU_AUX_SLICE_MS=40"]
        if arm == "yunshu_ane":
            sets.append("YUNSHU_AUX_PLACEMENT=rerank=ane,embedding=ane")
        return [{"name": "main", "port": port, "kind": "yunshu", "sets": sets}]
    if arm == "separate":
        aux_sets = [
            "YUNSHU_AUX_SLICE_MS=0"
        ]  # a plain second server: nothing slices, nothing coordinates
        return [
            {"name": "main", "port": port, "kind": "yunshu", "sets": []},
            {"name": "aux", "port": port + 1, "kind": "yunshu", "sets": aux_sets},
        ]
    if arm == "omlx":
        return [{"name": "main", "port": port, "kind": "omlx", "sets": []}]
    raise ValueError(f"unknown arm {arm}")


def route_for(arm: str, cell: str, servers: dict[str, int]) -> int:
    """The port a cell's aux call goes to: the aux process in the separate arms, else the one server."""
    if cell != "none" and "aux" in servers:
        return servers["aux"]
    return servers["main"]


def repeats(nframes: int, rate: int, seconds: float) -> int:
    """Whole repeats of a clip of ``nframes`` at ``rate`` that make about ``seconds``."""
    return max(1, round(seconds * rate / max(1, nframes)))


def wav_of(path: Path, seconds: float) -> bytes:
    """A wav of about ``seconds`` made by repeating ``path`` (whole repeats), 16-bit mono as the source."""
    with wave.open(str(path)) as r:
        params, frames = r.getparams(), r.readframes(r.getnframes())
    n = repeats(params.nframes, params.framerate, seconds)
    out = io.BytesIO()
    with wave.open(out, "wb") as o:
        o.setparams(params)
        o.writeframes(frames * n)
    return out.getvalue()


def footprint_gb(pid: int) -> float | None:
    """Physical footprint of one process in GiB (macOS ``footprint``); None where it cannot be read."""
    try:
        txt = subprocess.run(
            ["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=20
        ).stdout
    except Exception:
        return None
    import re

    m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB)", txt)
    if not m:
        return None
    return (
        float(m.group(1)) * {"KB": 1 / 1024**2, "MB": 1 / 1024, "GB": 1.0}[m.group(2)]
    )


class MemPeak:
    """Peak of the summed footprint of every process in ``pids`` (all servers of one arm)."""

    def __init__(self, pids: list[int]):
        self.pids, self.peak, self.last = pids, 0.0, 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._t.start()

    def reset(self) -> None:
        self.peak = 0.0

    def _run(self) -> None:
        while not self._stop.is_set():
            vals = [footprint_gb(p) for p in self.pids]
            if all(v is not None for v in vals):
                self.last = sum(vals)  # type: ignore[arg-type]
                self.peak = max(self.peak, self.last)
            self._stop.wait(2.0)

    def stop(self) -> None:
        self._stop.set()


# ── servers ───────────────────────────────────────────────────────────────────


def make_qwen4_shim(dst: Path, src: Path) -> None:
    """oMLX's mlx-vlm ships the qwen4_exp package only; the official qwen4_moe release is that architecture (Yunshu does the
    same rename in arch/qwen4/hooks.py loader_config). A directory of symlinks, with config.json's model types renamed."""
    dst.mkdir(parents=True)
    for f in src.iterdir():
        if f.name != "config.json":
            (dst / f.name).symlink_to(f)
    cfg = json.loads((src / "config.json").read_text())

    def rename(c: dict, suffix: str = "") -> None:
        t = c.get("model_type")
        if isinstance(t, str) and t == f"qwen4_moe{suffix}":
            c["model_type"] = f"qwen4_exp{suffix}"

    rename(cfg)
    for key, suffix in (("text_config", "_text"), ("vision_config", "_vision")):
        if isinstance(cfg.get(key), dict):
            rename(cfg[key], suffix)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))


def start_server(spec: dict, work: Path, ready_s: float) -> subprocess.Popen:
    env = {
        k: v
        for k, v in _hermetic.scrub()[0].items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_", "OMLX_"))
    }
    env.update(HF_HUB_OFFLINE="1", NO_PROXY="127.0.0.1")
    log = (work / f"server-{spec['name']}.log").open("wb")
    if spec["kind"] == "yunshu":
        from s28_ab import serve_cmd

        env["PYTHONPATH"] = f"{HERE.parents[1] / 'python'}:{OVERLAY}"
        cmd, cwd = serve_cmd(spec["port"], spec["sets"]), str(HERE.parents[1])
    else:
        mdir = work / "omlx-models"
        base = work / "omlx-base"
        mdir.mkdir(parents=True, exist_ok=True)
        base.mkdir(parents=True, exist_ok=True)
        for name, src in [("Qwen4-35B-A3B-oQ4e-mtp", QWEN4_DIR)] + [
            (v, MODELS / v) for v in AUX.values()
        ]:
            link = mdir / name
            if link.exists() or link.is_symlink():
                continue
            if src == QWEN4_DIR:
                make_qwen4_shim(link, src)
            else:
                link.symlink_to(src)
        cmd = [
            f"{OMLX_VENV}/bin/python",
            "-m",
            "omlx.cli",
            "serve",
            "--model-dir",
            str(mdir),
            "--base-path",
            str(base),
            "--host",
            "127.0.0.1",
            "--port",
            str(spec["port"]),
            "--api-key",
            OMLX_KEY,
        ] + spec["sets"]
        cwd = str(work)
        env["PYTHONPATH"] = OMLX_OVERLAY
    proc = subprocess.Popen(
        cmd,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=_hermetic.server_env(declared=env),
        cwd=cwd,
        start_new_session=True,
    )
    import httpx

    t0 = time.monotonic()
    path = "/health/ready" if spec["kind"] == "yunshu" else "/v1/models"
    hdr = {"Authorization": f"Bearer {OMLX_KEY}"} if spec["kind"] == "omlx" else {}
    while time.monotonic() - t0 < ready_s:
        if proc.poll() is not None:
            raise RuntimeError(f"{spec['name']} server exited rc={proc.returncode}")
        with contextlib.suppress(Exception):
            if (
                httpx.get(
                    f"http://127.0.0.1:{spec['port']}{path}", headers=hdr, timeout=3
                ).status_code
                == 200
            ):
                return proc
        time.sleep(3)
    raise RuntimeError(f"{spec['name']} server not ready in {ready_s}s")


class Prod(sc.Prod):
    """sc.Prod over a server that may not be Yunshu (no /v1/yunshu/* routes): only base + http are used by the victims."""

    def __init__(self, port: int, key: str | None):
        import httpx

        self.base = f"http://127.0.0.1:{port}"
        self._key = key or ""
        self.http = httpx.Client(
            base_url=self.base,
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=httpx.Timeout(900.0, connect=10.0),
        )


def local_counter():
    """Exact Qwen4 token counts from the checkpoint's own tokenizer, in this process (no server route needed)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(QWEN4_DIR), trust_remote_code=True)

    def count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False)) if text else 0

    return count


# ── cells ─────────────────────────────────────────────────────────────────────


class HttpArm(sw.Arm):
    """One aux call over HTTP to ``prod``; ``fn(prod) -> dict`` returns the fidelity fields of that call."""

    def __init__(self, name, kind, prod, fn, ref=None):
        super().__init__(name, kind)
        self.prod, self.fn, self.last = prod, fn, {}

    def setup(self):
        self.last = self.fn(self.prod)  # loads the model on demand (not measured)
        self.last = self.fn(self.prod)
        return {k: v for k, v in self.last.items() if k != "vec"}

    def call(self):
        self.last = self.fn(self.prod)


def _post(prod, path, **kw):
    r = prod.http.post(path, **kw)
    if r.status_code != 200:
        raise RuntimeError(f"{path} http {r.status_code}: {r.text[:200]}")
    return r


def make_cells(
    arm: str, ports: dict[str, int], work: Path, only: list[str], key: str | None
):
    """(cell name, kind, prod used, call) for every requested cell, or an unsupported marker."""
    shot_text = sc.make_screenshot(work / "screenshot.png")
    shot = work / "screenshot.png"
    omlx = arm == "omlx"
    prods = {n: Prod(p, key) for n, p in ports.items()}
    aux = prods.get("aux", prods["main"])
    out = []

    def embed(p):
        r = _post(
            p, "/v1/embeddings", json={"model": AUX["embed"], "input": sn.texts32()}
        )
        v = np.array([d["embedding"] for d in r.json()["data"]], np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return {"dim": int(v.shape[1]), "vec": v}

    docs = sn.docs20()

    def rerank(p):
        r = _post(
            p,
            "/v1/rerank",
            json={"model": AUX["rerank"], "query": sn.QUERY, "documents": docs},
        )
        s = np.zeros(len(docs))
        for x in r.json()["results"]:
            s[x["index"]] = x["relevance_score"]
        return {"scores": s.tolist(), "vec": s}

    def speech_bytes(p, text):
        return _post(
            p,
            "/v1/audio/speech",
            json={
                "model": AUX["tts"],
                "input": text,
                "voice": "af_heart",
                "response_format": "wav",
            },
        ).content

    voice = work / "voice.wav"

    def ensure_voice():
        if not voice.exists():
            voice.write_bytes(speech_bytes(aux, SPEECH))

    def asr(seconds):
        def f(p):
            ensure_voice()
            with wave.open(str(voice)) as r:
                n = repeats(r.getnframes(), r.getframerate(), seconds)
            r = _post(
                p,
                "/v1/audio/transcriptions",
                files={"file": ("a.wav", wav_of(voice, seconds), "audio/wav")},
                data={"model": AUX["asr"]},
            )
            return {
                "wer": round(
                    sc.wer(" ".join([SPEECH] * n), r.json().get("text", "")), 4
                ),
                "repeats": n,
            }

        return f

    def tts(p):
        b = speech_bytes(p, TTS_TEXT)
        return {"bytes": len(b)}

    def ocr(p):
        if omlx:
            b64 = base64.b64encode(shot.read_bytes()).decode()
            r = _post(
                p,
                "/v1/chat/completions",
                json={
                    "model": AUX["ocr"],
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": "data:image/png;base64," + b64
                                    },
                                },
                                {
                                    "type": "text",
                                    "text": "Read all the text in this image.",
                                },
                            ],
                        }
                    ],
                    "max_tokens": 1024,
                    "temperature": 0,
                },
            )
            text = r.json()["choices"][0]["message"]["content"] or ""
        else:
            with shot.open("rb") as fh:
                r = _post(
                    p,
                    "/v1/ocr",
                    files={"file": ("s.png", fh, "image/png")},
                    data={"model": AUX["ocr"]},
                )
            text = r.json().get("text") or ""
        return {"cer": round(sc.cer(shot_text, text), 4), "chars": len(text)}

    table = {
        "embed": ("embed", embed),
        "rerank": ("rerank", rerank),
        "asr10": ("asr", asr(10.0)),
        "asr70": ("asr", asr(70.0)),
        "tts": ("tts", tts),
        "ocr": ("ocr", ocr),
    }
    for c in only:
        if c == "none":
            out.append(("none", "none", None, None))
            continue
        kind, fn = table[c]
        out.append((f"{arm}:{c}", kind, aux if c != "none" else prods["main"], fn))
    return out


def decode_peek_ok(prod) -> None:
    """A 4-token chat so the main LLM is resident before any victim starts (fails closed on a model the arm cannot load)."""
    prod.http.post(
        "/v1/chat/completions",
        json={
            "model": sc.LLM_MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
        },
        timeout=1800,
    ).raise_for_status()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arm", required=True, choices=["yunshu", "yunshu_ane", "omlx", "separate"]
    )
    ap.add_argument("--cells", default=",".join(ALL_CELLS))
    ap.add_argument("--concs", default="1,2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument("--ready-s", type=float, default=900)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument(
        "--ref",
        default="",
        help="npz of the reference embeddings / rerank scores (written when absent)",
    )
    ap.add_argument(
        "--after",
        action="append",
        default=[],
        help="a command run after the cells with the servers still up; {url} {aux_url} {work} are filled in (the turns)",
    )
    ap.add_argument("--dry", action="store_true")
    ap.add_argument(
        "--preflight",
        action="store_true",
        help="load every model, send one request per route (arm.setup), skip the measurement",
    )
    a = ap.parse_args(argv)
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    cells = [c for c in a.cells.split(",") if c]
    servers = arm_servers(a.arm, a.port, work)
    if a.dry:
        print(json.dumps({"arm": a.arm, "servers": servers, "cells": cells}))
        return 0
    procs: list[subprocess.Popen] = []
    mem = None
    failed = 0
    try:
        for s in servers:
            procs.append(start_server(s, work, a.ready_s))
        ports = {s["name"]: s["port"] for s in servers}
        key = OMLX_KEY if a.arm == "omlx" else None
        mem = MemPeak([p.pid for p in procs])
        mem.start()
        main_prod = Prod(ports["main"], key)
        decode_peek_ok(main_prod)
        count = local_counter()
        power = sw.PowerSampler()
        ref = Path(a.ref) if a.ref else work / "ref.npz"
        refd = dict(np.load(ref)) if ref.exists() and ref.stat().st_size else {}
        newref: dict = {}
        threading.Thread(
            target=lambda: [
                time.sleep(30)
                or print("heartbeat", time.strftime("%H:%M:%S"), flush=True)
                for _ in iter(int, 1)
            ],
            daemon=True,
        ).start()
        for name, kind, prod, fn in make_cells(a.arm, ports, work, cells, key):
            arm = (
                sw.NoneArm("none", "none")
                if kind == "none"
                else HttpArm(name, kind, prod, fn)
            )
            try:
                info = arm.setup()
            except Exception as e:
                rec = {
                    "cell": name,
                    "ok": False,
                    "stage": "setup",
                    "arm_id": a.arm,
                    "supported": None,
                    "error": repr(e)[:400],
                }
                out.open("a").write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
                failed += 1
                continue
            vec = (
                getattr(arm, "last", {}).get("vec")
                if kind in ("embed", "rerank")
                else None
            )
            fid: dict = {}
            if vec is not None:
                if name.split(":")[1] in refd:
                    r0 = refd[name.split(":")[1]]
                    if kind == "embed":
                        c = (vec * r0).sum(1)
                        fid = {
                            "cos_min": round(float(c.min()), 5),
                            "cos_mean": round(float(c.mean()), 5),
                        }
                    else:
                        fid = sw.rank_agreement(r0, vec)
                else:
                    newref[name.split(":")[1]] = vec
            if a.preflight:
                rec = {
                    "cell": name,
                    "ok": True,
                    "preflight": True,
                    "setup": info,
                    "arm_id": a.arm,
                    "mem_peak_gb": round(mem.peak, 1),
                }
                out.open("a").write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
                continue
            for conc in [int(x) for x in a.concs.split(",")]:
                mem.reset()
                try:
                    rec = sw.run_cell(main_prod, count, arm, conc, power, work)
                    rec.update(ok=True, setup=info, fidelity=fid)
                except Exception as e:
                    rec = {
                        "cell": f"{name}:c{conc}",
                        "ok": False,
                        "error": repr(e)[:400],
                    }
                    failed += 1
                rec.update(
                    arm_id=a.arm,
                    round=a.round,
                    mem_peak_gb=round(mem.peak, 1),
                    mem_last_gb=round(mem.last, 1),
                    ts=time.time(),
                )
                with out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
        for cmd in a.after:
            import shlex

            argv2 = shlex.split(
                cmd.format(
                    url=f"http://127.0.0.1:{ports['main']}",
                    aux_url=f"http://127.0.0.1:{ports.get('aux', ports['main'])}",
                    work=str(work),
                )
            )
            rc = subprocess.run(argv2, check=False).returncode
            print(json.dumps({"after": argv2[:3], "rc": rc}), flush=True)
            failed += 1 if rc else 0
        if newref:
            np.savez(ref, **newref)
        with out.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "complete": True,
                        "failed": failed,
                        "arm_id": a.arm,
                        "round": a.round,
                    }
                )
                + "\n"
            )
        return 1 if failed else 0
    finally:
        if mem:
            mem.stop()
        for p in procs:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
        for p in procs:
            with contextlib.suppress(Exception):
                p.wait(30)


if __name__ == "__main__":
    raise SystemExit(main())
