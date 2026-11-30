"""One family's prefill capture, end to end: serve a (tiny) checkpoint in this process with the capture hooks installed, prefill one prompt, and print whether a window was written.

  python -m kldcap.family_probe MODEL_DIR [--cpu]     (a gpuq job on the GPU; the unit test runs it with --cpu)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path


def main(argv: list[str]) -> int:
    import mlx.core as mx

    cpu = "--cpu" in argv
    model_dir = [a for a in argv if not a.startswith("--")][0]
    if cpu:
        mx.set_default_device(mx.cpu)
    out = Path(tempfile.mkdtemp())
    os.environ["KLD_CACHE_DIR"] = str(out)
    (out / "_current.json").write_text(json.dumps({"wid": "w0", "forced": []}))
    from tests.support.cpu_serve import serve

    from . import capture

    arch = capture.detect_arch(model_dir)
    capture.install("base", arch)
    with serve(model_dir, YUNSHU_DRAFT="off", YUNSHU_APC_DISK="0", YUNSHU_APC_MEMORY_GB="0", YUNSHU_NEXT_TURN_PREFILL="off") as (client, _engine):
        r = client.post("/v1/completions", json={"model": "x", "prompt": "the quick brown fox " * 30, "max_tokens": 1, "temperature": 0})
        assert r.status_code == 200, r.text
        prompt_tokens = r.json()["usage"]["prompt_tokens"]
    import numpy as np

    f = out / "w0.npz"
    print(json.dumps({"arch": arch, "prompt_tokens": prompt_tokens, "window": f.exists(), "positions": int(np.load(f)["ids"].shape[0]) if f.exists() else 0, "files": sorted(p.name for p in out.iterdir())}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
