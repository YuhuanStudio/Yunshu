"""Qwen3-Omni's text replies: stock mlx-vlm against the served engine on the same prompts and clips, greedy and at
the Realtime default temperature. A reply that runs on past its end or repeats itself is counted as broken on
either side; the question is whether only one side does it.

Stock runs in its own process (``--stock``) so its weights are gone before the server loads.
"""

import argparse
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

QUESTION = "Answer the question in the recording in one short sentence."
TEXTS = ("What is seven plus five?", "What color is a ripe banana?")
SETTINGS = ((0.0, 0), (0.8, 1), (0.8, 2), (0.8, 3))  # temperature, seed
MAX_TOKENS = 200


def broken(reply: str, tokens: int) -> str:
    """Why a short answer is not one: a template marker, a run to the limit, or one word over and over."""
    if "<|im_" in reply:
        return "template marker in the reply"
    if tokens >= MAX_TOKENS:
        return "ran to the token limit"
    words = reply.split()
    if len(words) >= 12 and len(set(words)) <= len(words) // 4:
        return "repetition"
    return ""


def cases(clips: list[Path]):
    for text in TEXTS:
        yield text, text, None
    for clip in clips:
        yield clip.name, QUESTION, clip


def stock(model_path: Path, clips: list[Path]) -> list[dict]:
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(str(model_path))
    rows = []
    for name, text, clip in cases(clips):
        for temperature, seed in SETTINGS:
            mx.random.seed(seed)
            prompt = apply_chat_template(
                processor, model.config, text, num_audios=1 if clip else 0
            )
            out = generate(
                model,
                processor,
                prompt,
                audio=[str(clip)] if clip else None,
                temperature=temperature,
                max_tokens=MAX_TOKENS,
                verbose=False,
            )
            rows.append(
                {
                    "case": name,
                    "temperature": temperature,
                    "seed": seed,
                    "reply": out.text,
                    "broken": broken(out.text, out.generation_tokens),
                }
            )
            print("stock", json.dumps(rows[-1], ensure_ascii=False), flush=True)
    return rows


def served(model_path: Path, clips: list[Path], scratch: Path, src: str, log: Path):
    import httpx
    from covaudit_session import Srv

    home = Path(tempfile.mkdtemp(prefix="omni-", dir=scratch))
    srv = Srv(
        str(model_path),
        src,
        home,
        home / "server.log",
        ["YUNSHU_APC_DISK=0", "YUNSHU_REALTIME_OMNI=off"],
    )
    rows = []
    try:
        srv.wait_ready()
        with httpx.Client(timeout=600) as client:
            for name, text, clip in cases(clips):
                content = [{"type": "text", "text": text}]
                if clip:
                    data = base64.b64encode(clip.read_bytes()).decode()
                    audio = {"data": data, "format": "wav"}
                    # The text stays first, like the stock arm's bare-text render above: the engine places
                    # the media where the message put it (SPEC-177); inserting the audio first asked a
                    # different question than the stock arm (SPEC-186).
                    content.append({"type": "input_audio", "input_audio": audio})
                for temperature, seed in SETTINGS:
                    r = client.post(
                        f"{srv.url}/v1/chat/completions",
                        json={
                            "model": srv.model_id,
                            "messages": [{"role": "user", "content": content}],
                            "temperature": temperature,
                            "seed": seed,
                            "max_tokens": MAX_TOKENS,
                        },
                    )
                    if r.status_code != 200:
                        raise RuntimeError(f"chat: {r.status_code} {r.text[:300]}")
                    out = r.json()
                    reply = out["choices"][0]["message"]["content"] or ""
                    tokens = out["usage"]["completion_tokens"]
                    rows.append(
                        {
                            "case": name,
                            "temperature": temperature,
                            "seed": seed,
                            "reply": reply,
                            "broken": broken(reply, tokens),
                        }
                    )
                    print("ours", json.dumps(rows[-1], ensure_ascii=False), flush=True)
    finally:
        srv.kill()
        log.write_bytes((home / "server.log").read_bytes()[-200_000:])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("clips", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    parser.add_argument("--stock", action="store_true", help="the stock side only")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stock_file = args.out.with_suffix(".stock.json")
    if args.stock:
        stock_file.write_text(json.dumps(stock(args.model, args.clips)))
        return
    subprocess.run([sys.executable, __file__, *sys.argv[1:], "--stock"], check=True)
    result = {"stock": json.loads(stock_file.read_text())}
    result["ours"] = served(
        args.model,
        args.clips,
        args.scratch,
        args.src,
        args.out.with_suffix(".server.log"),
    )
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    for side, rows in result.items():
        bad = [r for r in rows if r["broken"]]
        print(f"{side}: {len(bad)} broken of {len(rows)}")


if __name__ == "__main__":
    main()
