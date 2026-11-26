"""ChunkIndex.search answers prefix terms from a sorted vocabulary, with the same ranking as the full scan."""

import math
import random

import pytest

from yunshu_console import docs_ask
from yunshu_console.docs_ask import FIELDS, ChunkIndex, tokens


class CountingStr(str):
    calls = 0

    def startswith(self, *a, **k):
        CountingStr.calls += 1
        return super().startswith(*a, **k)


def corpus(n, rng):
    vocab = [f"w{rng.randrange(40)}{rng.choice('abc')}x" for _ in range(60)] + [
        "setting",
        "settings",
        "cache",
    ]
    return [
        {
            "slug": f"p{i // 4}",
            "title": " ".join(rng.choices(vocab, k=3)),
            "description": " ".join(rng.choices(vocab, k=3)),
            "searchText": " ".join(rng.choices(vocab, k=12)),
        }
        for i in range(n)
    ]


def reference_bm25(idx, terms):
    n = len(idx.chunks)
    scores = [0.0] * n
    for field, boost in FIELDS.items():
        avg = idx.averages[field] or 1
        for i, words in enumerate(idx.fields[field]):
            score = 0.0
            for term in terms:
                for word in [w for w in words if w.startswith(term)]:
                    tf = 1 / max(1, len(words))
                    count = idx.counts[field][word]
                    idf = math.log(1 + (n - count + 0.5) / (count + 0.5))
                    score += (
                        idf
                        * (0.5 + tf * 2.2)
                        / (tf + 1.2 * (0.25 + 0.75 * len(words) / avg))
                        * boost
                    )
            scores[i] += score
    ranked = sorted(range(n), key=lambda i: (-scores[i], i))
    return [(i, scores[i]) for i in ranked if scores[i] > 0]


def test_same_scores_as_the_full_scan():
    rng = random.Random(7)
    idx = ChunkIndex(corpus(300, rng))
    for q in ("setting cache", "w1 w2a w3", "se", "cache settings w12ax", "zzz", "w"):
        terms = tokens(q)
        assert idx.bm25(terms) == reference_bm25(idx, terms)


@pytest.mark.parametrize("n", [100, 400, 1600])
def test_search_does_not_test_every_word(monkeypatch, n):
    real = docs_ask.tokens
    monkeypatch.setattr(docs_ask, "tokens", lambda t: [CountingStr(w) for w in real(t)])
    idx = ChunkIndex(corpus(n, random.Random(1)))
    CountingStr.calls = 0
    idx.search("setting cache w1")
    assert CountingStr.calls <= 200  # old: terms x words of every chunk (n x 20 x 3)
