"""``yunshu serve`` with an in-process stack sampler: every 10 ms the Python stack of every other thread is counted
(leaf-most 6 frames, yunshu/mlx_lm/mlx_vlm frames only) and the counts are rewritten to $SAMPLE_OUT every 3 s.
Used by warm_repeat_probe.py --sample; run under gpuq."""

import collections
import json
import os
import sys
import threading
import time
import traceback


def sampler(out):
    me = threading.get_ident()
    counts: collections.Counter = collections.Counter()
    last = 0.0
    while True:
        time.sleep(0.01)
        for tid, frame in sys._current_frames().items():
            if tid == me:
                continue
            st = [
                f"{os.path.basename(f.filename)}:{f.name}:{f.lineno}"
                for f in traceback.extract_stack(frame)
            ]
            st = [
                s
                for s in st
                if not s.startswith(("threading.py", "selectors.py", "base_events.py"))
            ][-6:]
            if st:
                counts[" < ".join(reversed(st))] += 1
        if time.time() - last > 3:
            last = time.time()
            with open(out + ".tmp", "w") as f:
                json.dump(counts.most_common(400), f)
            os.replace(out + ".tmp", out)


threading.Thread(target=sampler, args=(os.environ["SAMPLE_OUT"],), daemon=True).start()
from yunshu_cli import main  # noqa: E402

sys.argv = ["yunshu", *sys.argv[1:]]
main()
