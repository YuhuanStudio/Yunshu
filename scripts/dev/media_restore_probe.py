#!/usr/bin/env python3
"""Does MediaRestoreCost.worth() decide right? The same image request at several prompt lengths, with every decision recorded.

    media_restore_probe.py --model-dir DIR --out result.json [--lengths 100,400,1500,4000] [--port 18995]

Serves DIR in this process (the gateway app, uvicorn in a thread) so the cost model can be observed: ``MediaRestoreCost.worth`` and
``observe`` are wrapped to record their inputs and verdicts. For each text length L after one image (a distinct noise image per length) it
sends: r1 cold; r2 and r3 repeats under the engine's own policy; r4 with the cost model reset to untrained (``worth`` is True: a forced
restore). Each request records cached_tokens, prompt_tokens, TTFT (stream, thinking off, 2 tokens) and the cost model state before it.
The question it answers: where r4 (restore) beats r1 (cold prefill) by more than noise while r2 / r3 did not restore, ``worth`` is wrong.
Needs the GPU: run it through gpuq."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
import urllib.request

SENTENCE = "The committee reviewed the quarterly report and noted several items that needed follow up before the next meeting. "


def noise_png(seed: int, size: int = 448) -> str:
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(seed)
    arr = (rng.random((size, size, 3)) * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def text_of(tokenizer, n_tokens: int) -> str:
    per = max(1, len(tokenizer.encode(SENTENCE, add_special_tokens=False)))
    return SENTENCE * max(1, n_tokens // per)


def ask(client, model: str, seed: int, text: str) -> dict:
    t0 = time.perf_counter()
    ttft = None
    usage = None
    for chunk in client.chat.completions.create(
        model=model,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=2,
        temperature=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": noise_png(seed)}},
                    {"type": "text", "text": text},
                ],
            }
        ],
    ):
        if ttft is None and chunk.choices and (chunk.choices[0].delta.content or chunk.choices[0].finish_reason):
            ttft = time.perf_counter() - t0
        if chunk.usage is not None:
            usage = chunk.usage
    details = getattr(usage, "prompt_tokens_details", None)
    return {
        "ttft_s": ttft,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "cached_tokens": getattr(details, "cached_tokens", None),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="100,400,1500,4000")
    ap.add_argument("--port", type=int, default=18995)
    a = ap.parse_args()
    os.environ["YUNSHU_MODEL"] = a.model_dir
    os.environ.setdefault("YUNSHU_AUTH_DISABLED", "true")
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))

    from yunshu_engine.apc_restore_cost import MediaRestoreCost

    decisions: list[dict] = []
    orig_worth, orig_observe = MediaRestoreCost.worth, MediaRestoreCost.observe

    def worth(self, checkpoint_bytes, prefix, suffix):
        verdict = orig_worth(self, checkpoint_bytes, prefix, suffix)
        decisions.append(
            {
                "kind": "worth", "checkpoint_bytes": checkpoint_bytes, "prefix": prefix, "suffix": suffix, "verdict": verdict,
                "cold_s": self.cold_s, "token_s": self.token_s, "revisit_s": self.revisit_s,
            }
        )  # fmt: skip
        return verdict

    def observe(self, tokens, cached, seconds):
        decisions.append({"kind": "observe", "tokens": tokens, "cached": cached, "seconds": seconds})
        return orig_observe(self, tokens, cached, seconds)

    MediaRestoreCost.worth, MediaRestoreCost.observe = worth, observe

    import uvicorn
    from openai import OpenAI

    from yunshu_gateway import main as gm

    app = gm.create_app()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(1800):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health/ready", timeout=2).read()
            break
        except Exception:
            time.sleep(1)
    else:
        raise SystemExit("server did not become ready")
    engine = app.state.registry.get_engine()
    client = OpenAI(base_url=f"http://127.0.0.1:{a.port}/v1", api_key="x", timeout=1800)
    model = client.models.list().data[0].id
    ask(client, model, 0, "warm up")  # kernels, processor, tokenizer caches
    rows = []
    for k, length in enumerate(int(x) for x in a.lengths.split(",")):
        text = text_of(engine._tokenizer, length)
        seed = 1000 + k
        row = {"text_tokens": length, "requests": []}
        mgr = engine._apc_backend
        trained = mgr.media_restore_cost  # the cost model as the engine trained it (restored after the forced request)
        for name in ("r1_cold", "r2_policy", "r3_policy", "r4_forced"):
            if name == "r4_forced":
                mgr.media_restore_cost = MediaRestoreCost()  # untrained: worth() is True
            state = {k2: getattr(mgr.media_restore_cost, k2) for k2 in ("cold_s", "token_s", "revisit_s", "skips")}
            n_before = len(decisions)
            time.sleep(1.0)
            result = ask(client, model, seed, text)
            result.update(name=name, cost_before=state, decisions=decisions[n_before:])
            row["requests"].append(result)
        mgr.media_restore_cost = trained
        rows.append(row)
    server.should_exit = True
    with open(a.out, "w") as out:
        json.dump({"model_dir": a.model_dir, "rows": rows}, out, indent=1)
    for row in rows:
        line = " | ".join(
            f"{r['name']}: cached {r['cached_tokens']}/{r['prompt_tokens']} ttft {r['ttft_s']:.3f}s" for r in row["requests"]
        )
        print(f"L={row['text_tokens']}: {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
