"""Compare two textapc_cut_ab.py outputs: text and logprobs per cell, plus cached tokens. Exit 1 on any difference."""

import json
import sys
from pathlib import Path

a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
bad = 0
print("alignment", a["alignment"], b["alignment"], "stride", a["stride"], b["stride"])
for x, y in zip(a["cells"], b["cells"], strict=True):
    same = x["text"] == y["text"] and x["logprobs"] == y["logprobs"]
    bad += not same
    print(
        x["cell"],
        "OK" if same else "DIFF",
        "cached",
        x["cached"],
        "->",
        y["cached"],
        "prompt",
        x["prompt_tokens"],
        y["prompt_tokens"],
    )
sys.exit(1 if bad else 0)
