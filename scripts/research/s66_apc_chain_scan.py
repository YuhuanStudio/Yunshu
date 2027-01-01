"""SPEC-66 Stage A evidence: the production APC chain scan (READ-ONLY).

The pinned-`cached_tokens` question ("do consecutive prompts diverge, or do the store and lookup
keys disagree?") is answered from the production checkpoints themselves: every exact-cache file's
safetensors header carries the rendered prompt's token_ids, so consecutive turns of one
conversation can be compared token-exactly without touching the running server.

    python scripts/research/s66_apc_chain_scan.py --apc "$YUNSHU_APC_DISK_DIR" \
        [--namespace 2734389456532858654] [--decode --model <model-dir>]

What it prints:
  * every same-namespace checkpoint (length, mtime, file),
  * the pairwise shared-prefix matrix compressed into chains: an entry A "covers" B when A is a
    token-exact prefix of B (B extends A) — a healthy conversation's tips form one such chain,
  * for each chain: whether every consecutive pair extends (append-stable) or diverges, and where,
  * with --decode: the tokenizer's rendering of the last ~400 tokens of each chain's entries, so a
    pinned position can be read against the conversation (message boundary? which field changed?).

Findings it reproduces (READY-66.md): the pinned conversations' tip chains extend perfectly
(323264 ⊂ 326400 ⊂ ... ⊂ 330176), the pinned entry is a full prefix of all of them, and the pinned
positions end at tool-call boundaries — the tokens never diverge; the lookup is what fails.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import time

import numpy as np

DEFAULT_NS = "2734389456532858654"


def scan(apc_dir: str, namespace: str | None):
    """(length, mtime_s, path, ids) of every exact-cache checkpoint in the namespace."""
    out = []
    for path in sorted(glob.glob(os.path.join(apc_dir, "**", "*"), recursive=True)):
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                if n <= 8 or n > 64_000_000:
                    continue
                hdr = json.loads(f.read(n))
            meta = hdr.get("__metadata__") or {}
            if namespace and str(meta.get("extra_hash", "")) != namespace:
                continue
            tids = meta.get("token_ids", "")
            ids = np.fromstring(tids, dtype=np.int64, sep=",") if tids else None
            if ids is None or not len(ids):
                continue
            out.append(
                (
                    len(ids),
                    os.path.getmtime(path),
                    path,
                    ids,
                )
            )
        except Exception:
            continue
    out.sort(key=lambda r: r[1])
    return out


def shared_prefix(a: np.ndarray, b: np.ndarray) -> int:
    m = min(len(a), len(b))
    diff = np.flatnonzero(a[:m] != b[:m])
    return int(diff[0]) if diff.size else m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--apc",
        default=os.environ.get("YUNSHU_APC_DISK_DIR") or None,
        required=os.environ.get("YUNSHU_APC_DISK_DIR") is None,
        help="the APC disk directory (YUNSHU_APC_DISK_DIR)",
    )
    ap.add_argument("--namespace", default=DEFAULT_NS)
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--model", default=None, help="model dir (needed with --decode)")
    a = ap.parse_args()

    rows = scan(a.apc, a.namespace)
    print(f"{len(rows)} same-namespace checkpoints under {a.apc}")
    for length, mtime, path, _ in rows:
        print(
            f"  {length:>7} {time.strftime('%m-%d %H:%M:%S', time.localtime(mtime))} {os.path.basename(path)[:40]}"
        )

    # chains: group entries by "covers" (exact-prefix) relations, longest first
    by_len = sorted(rows, key=lambda r: -r[0])
    covered: set[int] = set()
    chains: list[list] = []
    for i, (li, mi, pi, ids_i) in enumerate(by_len):
        if i in covered:
            continue
        chain = [(li, mi, pi, ids_i)]
        for j in range(i + 1, len(by_len)):
            if j in covered:
                continue
            lj, mj, pj, ids_j = by_len[j]
            if shared_prefix(ids_i, ids_j) == li:  # ids_i is an exact prefix of ids_j
                chain.append((lj, mj, pj, ids_j))
                covered.add(j)
        chains.append(chain)

    print(
        "\n== chains (each entry a token-exact prefix of the next = append-stable) =="
    )
    for chain in chains:
        if len(chain) < 2:
            print(
                f"  singleton: {chain[0][0]} tokens @ {time.strftime('%H:%M:%S', time.localtime(chain[0][1]))} {os.path.basename(chain[0][2])[:30]}"
            )
            continue
        print(f"  chain of {len(chain)}:")
        for (la, ma, pa, ida), (lb, mb, pb, idb) in zip(chain, chain[1:]):
            sp = shared_prefix(ida, idb)
            verdict = "EXTENDS" if sp == la else f"DIVERGES at {sp}"
            print(
                f"    {la:>7} ({time.strftime('%H:%M:%S', time.localtime(ma))}) -> {lb:>7} "
                f"({time.strftime('%H:%M:%S', time.localtime(mb))}): sp={sp} {verdict}"
            )

    if a.decode:
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
        import prompt_len

        tok = prompt_len.load_tokenizer(a.model)
        print("\n== decoded tails (last 400 tokens of each chain entry) ==")
        for chain in chains:
            for length, mtime, path, ids in chain:
                text = tok.decode(ids[max(0, length - 400) : length])
                print(
                    f"--- {length} tokens @ {time.strftime('%H:%M:%S', time.localtime(mtime))} ---"
                )
                print(text[-600:])
                print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
