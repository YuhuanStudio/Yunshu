"""Offline replay of the model-free proposers (mlx-free, CPU): n-gram (lps), suffix and the CopyDrafter lookup.

A proxy, not a serve: the 'model output' is a real text (a mutated copy of the prompt file, a similar file, an unrelated
document) and a proposal is accepted as far as it equals that text, which is what greedy verify keeps. Reports tokens per
verify step (1 + accepted), the share of steps that proposed, drafted tokens per accepted token, and host microseconds per
propose call. The serve-level number (paired speed, spec_drafted > 0 on every arm) is the gpuq A/B; this ranks candidates.

    python scripts/research/proposer_replay.py TOKENIZER_JSON [--files N]
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

K = 5
COST = 0.06  # a verify step costs 1 + COST per drafted position (the order of a 7B 4-bit window on the M5)


class CopyProposer:
    """The CopyDrafter lookup behind the proposer interface (candidate for the one proposer)."""

    def __init__(self, ngram: int = 2, min_match: int = 2) -> None:
        from yunshu_engine.copy_drafter import CopyConfig, CopyDrafter

        self.d = CopyDrafter(CopyConfig(ngram=ngram, min_match=min_match), max_draft=K)
        self.min_match = min_match

    def propose(self, ctx: list[int]) -> list[int]:
        have = len(self.d.ctx)
        self.d.extend(ctx[have:])
        prop = self.d.lookup(K)
        return prop if self.d.last_match >= self.min_match else []


def arms() -> dict:
    from yunshu_engine.ngram_proposer import NgramConfig, NgramProposer
    from yunshu_engine.suffix_proposer import SuffixConfig, SuffixProposer

    big = 1 << 24
    return {
        "ngram(min1)": lambda: NgramProposer(
            NgramConfig(max_n=5, k=K, mode="lps", max_model_len=big)
        ),
        "ngram(min2)": lambda: NgramProposer(
            NgramConfig(min_n=2, max_n=5, k=K, mode="lps", max_model_len=big)
        ),
        "suffix": lambda: SuffixProposer(
            SuffixConfig(max_draft=K, max_trie_depth=80, max_model_len=big)
        ),
        "copy(2,2)": lambda: CopyProposer(2, 2),
        "copy(3,4)": lambda: CopyProposer(3, 4),
    }


def replay(make, prompt: list[int], out: list[int]) -> dict:
    prop = make()
    i = steps = proposed_steps = drafted = accepted = 0
    spent = 0.0
    calls = 0
    while i < len(out):
        ctx = prompt + out[:i]
        t = time.perf_counter()
        draft = [int(x) for x in prop.propose(ctx)][:K]
        spent += time.perf_counter() - t
        calls += 1
        n = 0
        while n < len(draft) and i + n < len(out) and draft[n] == out[i + n]:
            n += 1
        steps += 1
        if draft:
            proposed_steps += 1
            drafted += len(draft)
            accepted += n
        i += n + 1
    return {
        "tps": len(out) / steps,
        "prop": proposed_steps / steps,
        "waste": (drafted - accepted) / max(1, len(out)),
        "wide": drafted / steps,
        "us": spent / calls * 1e6,
    }


def main() -> None:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(sys.argv[1])
    nfiles = (
        int(sys.argv[sys.argv.index("--files") + 1]) if "--files" in sys.argv else 6
    )
    rnd = random.Random(7)
    py = sorted(
        (ROOT / "python" / "yunshu_engine").glob("*.py"),
        key=lambda p: -p.stat().st_size,
    )[:60]
    docs = sorted((ROOT / "docs" / "guides").glob("*.md"))[:40]
    rnd.shuffle(py)
    rnd.shuffle(docs)
    enc = lambda p: tok.encode(p.read_text(errors="ignore")[:60000]).ids  # noqa: E731
    cases = {
        "code edit (mutated copy)": [],
        "code, other file": [],
        "prose, other doc": [],
    }
    for p, q in zip(py[:nfiles], py[nfiles : 2 * nfiles], strict=False):
        a = p.read_text(errors="ignore")[:30000].splitlines(keepends=True)
        b = [ln if rnd.random() > 0.06 else ln.replace("self", "this") for ln in a]
        cases["code edit (mutated copy)"].append(
            (tok.encode("".join(a)).ids, tok.encode("".join(b)).ids[:1500])
        )
        cases["code, other file"].append((enc(p), enc(q)[:1500]))
    for p, q in zip(docs[:nfiles], docs[nfiles : 2 * nfiles], strict=False):
        cases["prose, other doc"].append((enc(p), enc(q)[:1500]))
    for name, items in cases.items():
        print(
            f"\n{name}  ({len(items)} cases, prompt ~{sum(len(a) for a, _ in items) // max(1, len(items))} tokens)"
        )
        print(
            f"  {'arm':<14}{'tok/step':>9}{'proposed':>10}{'wasted/tok':>12}{'us/propose':>12}{'vs plain':>10}"
        )
        for arm, make in arms().items():
            rs = [replay(make, a, b) for a, b in items]
            m = {k: sum(r[k] for r in rs) / len(rs) for k in rs[0]}
            print(
                f"  {arm:<14}{m['tps']:>9.2f}{m['prop']:>10.2f}{m['waste']:>12.2f}{m['us']:>12.1f}{m['tps'] / (1 + COST * m['wide']):>10.2f}"
            )


if __name__ == "__main__":
    main()
