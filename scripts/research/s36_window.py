"""SPEC-36 window: an ASR model served beside Qwen4 decode (1 and 2 victim streams), one private server per job.

Cells ``asr:<model>:<clip>`` post a transcription to the private server back to back for >= 10 s while the victims decode, and
report Qwen4 tok/s kept, the worst decode gap, the call latency alone-vs-under-load and the transcript quality. The server
runs from this worktree's venv (mlx-audio with Cohere Transcribe 2), with ``--set YUNSHU_AUX_SLICE_MS=0|40`` for the unsliced
base and the sliced candidate. Reuses the S31 window machinery (Victim, summarize, run_cell).

Usage: python s36_window.py --cells asr:whisper-small:10s,asr:whisper-small:70s --out OUT.jsonl --work DIR --set YUNSHU_AUX_SLICE_MS=40
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "python"))
import s28_ab  # noqa: E402
import s28_coexist as sc  # noqa: E402
import s31_window as sw  # noqa: E402

from yunshu_verify import paths as host  # noqa: E402

VENV_PY = str(HERE.parents[1] / ".venv/bin/python")
S34 = host.BUILD_ROOT / "rsi/results/s34"
SPEECH = (
    "Please remind me that the quarterly review starts at nine tomorrow, and send the summary "
    "to the whole team before lunch."
)
MODEL_IDS = {
    "whisper-small": "whisper-small-mlx",
    "whisper-large-v3": "whisper-large-v3-mlx",
    "qwen3-asr": "Qwen3-ASR-1.7B-bf16",
    "cohere-2": "cohere-transcribe-2.0",
    "cohere-2-nano": "cohere-transcribe-2.0-nano",
}
CLIPS = {
    "10s": (S34 / "clip-10s.wav", SPEECH),
    "70s": (S34 / "clip-70s.wav", " ".join([SPEECH] * 7)),
}


def parse_cell(spec: str) -> tuple[str, str]:
    """``asr:<model>:<clip>`` -> (model key, clip name); anything else is a typo, not a cell."""
    kind, _, rest = spec.partition(":")
    model, _, clip = rest.partition(":")
    if kind != "asr" or model not in MODEL_IDS or clip not in CLIPS:
        raise ValueError(
            f"bad cell {spec!r}: asr:<{'|'.join(MODEL_IDS)}>:<{'|'.join(CLIPS)}>"
        )
    return model, clip


class AsrArm(sw.Arm):
    """Back-to-back transcription calls over HTTP (temperature 0: the same decode every call)."""

    def __init__(self, prod, model: str, clip: str):
        super().__init__(f"asr:{model}:{clip}", "asr")
        self.prod, self.model, self.clip = prod, model, clip
        self.path, self.ref = CLIPS[clip]

    def _post(self) -> str:
        with self.path.open("rb") as fh:
            r = self.prod.http.post(
                "/v1/audio/transcriptions",
                data={
                    "model": MODEL_IDS[self.model],
                    "language": "en",
                    "temperature": "0",
                },
                files={"file": ("a.wav", fh, "audio/wav")},
                timeout=600,
            )
        if r.status_code != 200:
            raise RuntimeError(f"asr http {r.status_code}: {r.text[:200]}")
        return r.json().get("text", "")

    def setup(self) -> dict:
        t0 = time.monotonic()
        text = self._post()  # loads the model on demand
        load_s = time.monotonic() - t0
        t0 = time.monotonic()
        text = self._post()
        return {
            "first_call_s": round(load_s, 2),
            "alone_call_s": round(time.monotonic() - t0, 3),
            "wer": round(sc.wer(self.ref, text), 4),
            "text": text[:160],
        }

    def call(self) -> None:
        self._post()


class NoPower:
    ok = False
    why = "not sampled in SPEC-36"

    def start(self, path) -> None:
        pass

    def stop(self) -> dict:
        return {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--concs", default="1,2")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--port", type=int, default=18994)
    ap.add_argument("--ready-s", type=float, default=600)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    cells = [parse_cell(x) for x in a.cells.split(",") if x]
    if a.dry:
        print(
            {
                "cells": cells,
                "sets": a.set,
                "clips_exist": {k: v[0].exists() for k, v in CLIPS.items()},
            }
        )
        return 0
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    s28_ab.PY = VENV_PY
    tree = str(HERE.parents[1])
    url = f"http://127.0.0.1:{a.port}"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_"))
    }
    env.update(
        PYTHONPATH=str(Path(tree) / "python"), HF_HUB_OFFLINE="1", NO_PROXY="127.0.0.1"
    )
    with (work / "server.log").open("wb") as lf:
        proc = subprocess.Popen(
            s28_ab.serve_cmd(a.port, a.set),
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            cwd=tree,
        )
    failed = 0
    try:
        s28_ab.wait_ready(url, proc, a.ready_s)
        prod = sc.Prod(base=url, key_file=None)
        prod.http.post(
            "/v1/chat/completions",
            json={
                "model": sc.LLM_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
            },
            timeout=900,
        ).raise_for_status()

        def beat():
            while True:
                time.sleep(30)
                print(f"heartbeat {time.strftime('%H:%M:%S')}", flush=True)

        threading.Thread(target=beat, daemon=True).start()

        def emit(rec: dict) -> None:
            with out.open("a") as f:
                f.write(json.dumps({**rec, "sets": a.set}) + "\n")
            print(json.dumps(rec), flush=True)

        count = sc.load_counter(prod)
        first = True
        for model, clip in cells:
            arm = AsrArm(prod, model, clip)
            try:
                info = arm.setup()
            except Exception as e:
                emit(
                    {
                        "cell": arm.name,
                        "ok": False,
                        "stage": "setup",
                        "error": repr(e)[:400],
                    }
                )
                failed += 1
                if first:
                    return 2
                continue
            for conc in [int(x) for x in a.concs.split(",")]:
                try:
                    rec = sw.run_cell(
                        prod,
                        count,
                        arm,
                        conc,
                        NoPower(),
                        work,
                        alone_s=6.0,
                        load_s=10.0,
                        tail_s=3.0,
                        warm_s=4.0,
                    )
                    rec.update(setup=info, ok=True)
                except Exception as e:
                    rec = {
                        "cell": f"{arm.name}:c{conc}",
                        "ok": False,
                        "error": repr(e)[:400],
                    }
                    failed += 1
                emit(rec)
                if first and not rec.get("ok"):
                    print("first cell failed; exiting", file=sys.stderr)
                    return 2
                first = False
        emit({"complete": True, "failed": failed})
        return 1 if failed else 0
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(30)


if __name__ == "__main__":
    raise SystemExit(main())
