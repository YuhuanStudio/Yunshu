"""SPEC-28 production-stop window job: every arm in one gpuq job, each against its own server (one victim per arm).

1. step1: branch tree, every aux flag at its default (behaves like main), all GPU cells + the Vision and torch-CPU arms;
2. A/B: base (main tree) and cand (branch, YUNSHU_AUX_SLICE_MS=40) on embedding / rerank / voice / document turns + the SDK turn.
Each step is its own process (one server at a time, killed on exit). A failed step is recorded and the next still runs;
the job exits nonzero if any step failed. Heartbeat lines come from the steps.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

HERE = Path(__file__).resolve().parent
PY = host.PYTHON
BRANCH = str(HERE.parents[1])
BASE = str(host.BUILD_ROOT / "tmp/s28-base")
W = Path(sys.argv[1] if len(sys.argv) > 1 else str(host.BUILD_ROOT / "tmp/s28-win"))
AB_CELLS = "embedding,rerank,turn:voice(asr+tts):gpu,turn:doc(ocr+embed):gpu"


def step(name: str, args: list[str]) -> int:
    print(f"=== step {name}", flush=True)
    rc = subprocess.run(
        [sys.executable, str(HERE / "s28_ab.py"), "--work", str(W), *args]
    ).returncode
    print(f"=== step {name} rc={rc}", flush=True)
    return rc


AUDIO = "tts:gpu:Kokoro-82M-bf16,asr:gpu:whisper-small-mlx,asr:gpu:Qwen3-ASR-1.7B-bf16,tts:gpu:Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16,turn:voice(asr+tts):gpu"


def main_audio() -> int:
    """Only the audio cells: step-1 server with them, then base and cand on the voice turn (audio routes need
    YUNSHU_ALLOW_AUTO_LOAD, set by s28_ab for its private servers)."""
    W.mkdir(parents=True, exist_ok=True)
    rcs = {
        "step1": step(
            "step1",
            [
                "--tree",
                BRANCH,
                "--arm",
                "step1",
                "--out",
                str(W / "audio-step1.jsonl"),
                "--cells",
                AUDIO,
                "--no-sdk",
            ],
        )
    }
    for rnd, arm_args in (
        ("base", ["--tree", BASE, "--arm", "base"]),
        (
            "cand",
            ["--tree", BRANCH, "--arm", "cand", "--set", "YUNSHU_AUX_SLICE_MS=40"],
        ),
    ):
        rcs[rnd] = step(
            rnd,
            [
                *arm_args,
                "--out",
                str(W / f"audio-ab-{rnd}.jsonl"),
                "--cells",
                "turn:voice(asr+tts):gpu",
            ],
        )
    print({"complete": True, "rcs": rcs}, flush=True)
    return 1 if any(rcs.values()) else 0


def main_ane() -> int:
    """The Core ML ANE arms (embedding, rerank) beside the Qwen4 victim of one server; run with the coreml venv's python."""
    W.mkdir(parents=True, exist_ok=True)
    rc = step(
        "ane",
        [
            "--tree",
            BRANCH,
            "--arm",
            "ane",
            "--out",
            str(W / "ane.jsonl"),
            "--arms",
            "ane",
            "--cells",
            "embedding:ane:CoreML-Qwen3-Embedding-0.6B,rerank:ane:CoreML-Qwen3-Reranker-0.6B",
            "--no-sdk",
        ],
    )
    print({"complete": True, "rc": rc}, flush=True)
    return rc


def main() -> int:
    if "ane" in sys.argv[2:]:
        return main_ane()
    if "audio" in sys.argv[2:]:
        return main_audio()
    W.mkdir(parents=True, exist_ok=True)
    rcs = {}
    rcs["step1"] = step(
        "step1",
        [
            "--tree",
            BRANCH,
            "--arm",
            "step1",
            "--out",
            str(W / "step1.jsonl"),
            "--arms",
            "gpu,ane,cpu",
            "--cells",
            "",
            "--no-sdk",
        ],
    )
    for rnd, arm_args in (
        ("base", ["--tree", BASE, "--arm", "base"]),
        (
            "cand",
            ["--tree", BRANCH, "--arm", "cand", "--set", "YUNSHU_AUX_SLICE_MS=40"],
        ),
    ):
        rcs[rnd] = step(
            rnd, [*arm_args, "--out", str(W / f"ab-{rnd}.jsonl"), "--cells", AB_CELLS]
        )
    print({"complete": True, "rcs": rcs}, flush=True)
    return 1 if any(rcs.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
