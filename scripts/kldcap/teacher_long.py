"""The exact teacher's records of the twelve long texts (``qlong.py``). A file of its own: ``teacher.py`` is part of the fingerprint of every stored teacher.

python -m kldcap.teacher_long --model DIR --out DIR --shard K/N"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import qlong, qplan, teacher


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--suite", default="texts")
    p.add_argument("--out", required=True)
    p.add_argument("--shard", default="0/1")
    a = p.parse_args(argv)
    from transformers import AutoTokenizer

    from . import capture

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(capture.tokenizer_dir(a.model))
    k, n = (int(x) for x in a.shard.split("/"))
    t0 = time.perf_counter()
    exact = teacher.Teacher(a.model)
    for w in qlong.corpus()[k::n]:
        ids = qplan.canonical(tok, w["text"])
        teacher.save(out, "ref", w["id"], exact.record(ids))
        print(json.dumps(dict(wid=w["id"], tokens=len(ids))), flush=True)
    exact.check()
    done = dict(
        job=os.environ.get("GPUQ_JOB_ID", ""),
        server="teacher",
        suite="texts",
        variants=["id"],
        wall_s=round(time.perf_counter() - t0, 1),
    )
    (out / f"_done.teacher.{k}of{n}.json").write_text(json.dumps(done))
    return 0


if __name__ == "__main__":
    sys.exit(main())
