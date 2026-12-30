"""Whether a checkpoint hears the recordings, served by us or by stock mlx-vlm (B-595; run under gpuq).

    gemma_audio_compare.py served|stock MODEL_DIR --clips clips.jsonl --out F.json [--repo CHECKOUT --work DIR] [--limit N]

Each clip is asked to be written down word for word; the report gives the word error rate over all clips and each
answer. The same prompt, clips and greedy decoding in both modes.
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
import importlib.util
import json
import os
import signal
import subprocess
import sys
import unicodedata
import urllib.request
from pathlib import Path

PROMPT = "Write down exactly what is said, nothing else."


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(c if c.isalnum() or c in "' " else " " for c in text).split()


def edits(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def score(rows: list[dict]) -> float:
    """Word errors over reference words, all clips together."""
    errors = sum(edits(words(r["ref"]), words(r["hyp"])) for r in rows)
    return errors / max(1, sum(len(words(r["ref"])) for r in rows))


def audio_body(model: str, audio_b64: str) -> dict:
    """The request the served arm sends: the text part first, then the audio.

    The stock arm renders the bare PROMPT with mlx-vlm, which appends the audio marker after the text, and
    the engine renders the media where the message put it (SPEC-177). Both arms must ask the same question:
    sending the audio part first rendered a different prompt than the stock arm, and SPEC-186 root-caused
    the Gemma 4 E4B 4-bit "quality gap" as exactly that confound.
    """
    return {
        "model": model,
        "max_tokens": 200,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": audio_b64, "format": "wav"},
                    },
                ],
            }
        ],
    }


def served_hearer(args):
    spec = importlib.util.spec_from_file_location(
        "served", Path(__file__).with_name("qsa_rows_decline_served.py")
    )
    served = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(served)
    work = Path(args.work)
    (work / "home").mkdir(parents=True, exist_ok=True)
    port = served.free_port()
    env = {
        **_hermetic.scrub()[0],
        "HOME": str(work / "home"),
        "PYTHONPATH": str(Path(args.repo) / "python"),
    }
    log = (work / "server.log").open("wb")
    proc = subprocess.Popen(
        [sys.executable, "-m", "yunshu_cli", "serve", "-m", args.model]
        + ["--port", str(port)],
        env=_hermetic.server_env(declared=env),
        cwd=args.repo,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    def stop() -> None:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        log.close()

    try:
        served.wait_up(proc, port)
        model = served.model_name(port)
    except BaseException:
        stop()
        raise

    def hear(clip: str) -> str:
        audio = base64.b64encode(Path(clip).read_bytes()).decode()
        body = audio_body(model, audio)
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        got = json.load(urllib.request.urlopen(request, timeout=600))
        return got["choices"][0]["message"].get("content") or ""

    return hear, stop


def stock_hearer(args):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(args.model)
    prompt = apply_chat_template(
        processor, model.config, PROMPT, num_audios=1, enable_thinking=False
    )

    def hear(clip: str) -> str:
        got = generate(
            model,
            processor,
            prompt,
            audio=[clip],
            max_tokens=200,
            temperature=0.0,
            verbose=False,
        )
        return getattr(got, "text", got)

    return hear, lambda: None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("served", "stock"))
    ap.add_argument("model")
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo")
    ap.add_argument("--work")
    ap.add_argument("--limit", type=int, default=40)
    args = ap.parse_args(argv)
    clips = [json.loads(x) for x in Path(args.clips).read_text().splitlines()]
    hear, stop = (served_hearer if args.mode == "served" else stock_hearer)(args)
    rows = []
    try:
        for i, clip in enumerate(clips[: args.limit]):
            rows.append({**clip, "hyp": hear(clip["file"])})
            if i == 0:
                print("first", repr(rows[0]["hyp"][:200]), flush=True)
    finally:
        stop()
    report = {"mode": args.mode, "model": args.model, "clips": len(rows)}
    report["wer"] = round(score(rows), 4)
    print(json.dumps(report), flush=True)
    Path(args.out).write_text(json.dumps({**report, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
