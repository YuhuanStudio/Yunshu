"""A resent image prompt (C27): how many tokens does the prefix cache restore on the second identical request?

python scripts/research/apc_image_resend.py --arm base=/tree --arm cand=/tree --model /path/vlm --out out.jsonl
"""

import argparse
import base64
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from apc_branch_ab import cached_of, chat  # noqa: E402
from apc_followup_ttft import launch, shutdown  # noqa: E402
from omni_apc_probe import png  # noqa: E402


def request(words: int):
    text = (
        "The image is part of this conversation. " * words
        + "Describe its colour in one word."
    )
    url = "data:image/png;base64," + base64.b64encode(png(rgb=(200, 30, 30))).decode()
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": text},
            ],
        }
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18997)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "a") as f:
        for spec in a.arm:
            name, tree = spec.split("=", 1)
            proc, url, log = launch(name, tree, a.model, a.port, 0, a.out)
            try:
                for words in (30, 120, 400):
                    for step in ("first", "resend"):
                        _, usage, secs = chat(url, request(words), 1)
                        row = dict(
                            arm=name,
                            words=words,
                            step=step,
                            prompt=usage.get("prompt_tokens"),
                            cached=cached_of(usage),
                            secs=round(secs, 2),
                        )
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        print(json.dumps(row), flush=True)
            finally:
                shutdown(proc, log)


if __name__ == "__main__":
    main()
