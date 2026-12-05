"""speed and golden executors against a fake server: the numbers carry their proofs and each seeded defect is caught."""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import executors, runner  # noqa: E402
from yunshu_verify.executors import Ctx  # noqa: E402
from yunshu_verify.executors import golden as gd  # noqa: E402
from yunshu_verify.spec import parse_cell  # noqa: E402

# wall-clock speed cells on a fake server: under 8 xdist workers the 20 ms warm sleeps jitter past the 10% noise bar
pytestmark = pytest.mark.serial

CARD = {
    "yunshu": {"prefix_cache": {"supported": True}, "reasoning": {"supported": False}}
}


class Fake:
    def __init__(self, **bugs):
        self.bugs, self.seen, self.lock = bugs, set(), threading.Lock()
        self.vocab = 50

    def toks(self, prompt: str, n: int) -> list[str]:
        seed = sum(map(ord, prompt)) % 7
        out = [f"t{(seed + i) % self.vocab}" for i in range(n)]
        if self.bugs.get("drift"):
            out[3] = "XX"
        return out

    def handle(self, req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/v1/models/"):
            return httpx.Response(200, json=CARD)
        body = json.loads(req.content)
        prompt = body["messages"][0]["content"]
        if "prompt_logprobs" in body:
            return self.scored(body, prompt)
        hit = prompt in self.seen and not self.bugs.get("never_hits")
        cold_claims_hit = self.bugs.get("cold_cached")
        with self.lock:
            self.seen.add(prompt)
        # TTFT long enough that scheduler jitter (a few ms) stays well under the 10% noise bar
        time.sleep(0.1 if hit else 0.3)
        n = body["max_tokens"]
        if self.bugs.get("stops_early"):
            n = min(n, 10)
        toks = self.toks(prompt, n)
        cached = 64 if (hit or cold_claims_hit) else 0
        usage = {
            "choices": [],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": n,
                "prompt_tokens_details": {"cached_tokens": cached},
            },
        }
        if not body.get("stream"):
            return httpx.Response(200, json={"choices": [{"message": {"content": " ".join(toks)}, "finish_reason": "length",
                                                           "logprobs": {"content": [{"token": t, "logprob": -0.1 * (i + 1)} for i, t in enumerate(toks)]}}],
                                             "usage": {}})  # fmt: skip
        step = self.step

        def stream():
            for t in toks:
                time.sleep(step())
                ev = {
                    "choices": [
                        {
                            "delta": {"content": t + " "},
                            "logprobs": {"content": [{"token": t, "logprob": -0.1}]},
                        }
                    ]
                }
                yield f"data: {json.dumps(ev)}\n\n".encode()
            yield f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode()

        return httpx.Response(
            200, content=stream(), headers={"content-type": "text/event-stream"}
        )

    def step(self) -> float:
        return 0.002

    def scored(self, body, prompt):
        shift = 0.5 if self.bugs.get("kl") else 0.0
        rows = [None]
        for i in range(30):
            top = [
                {"token_id": j, "logprob": math.log(p)}
                for j, p in enumerate(
                    [0.6 - (shift if i % 2 else 0), 0.2 + (shift if i % 2 else 0), 0.1]
                )
            ]
            rows.append(
                {"token_id": 0, "logprob": top[0]["logprob"], "top_logprobs": top}
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "x"}, "prompt_logprobs": rows}]},
        )


def cell(kind, **params):
    base = {
        "covers": ["route:x"],
        "level": "L2",
        "kind": kind,
        "target": ["server"],
        "est_s": 5,
    }
    return parse_cell("c", {**base, **params}, "t.toml")


def run(c, fake):
    client = httpx.Client(
        base_url="http://t", transport=httpx.MockTransport(fake.handle)
    )
    out, _ = runner.run_cell(
        c, Ctx(client=client, model={"id": "fake"}, vars={"model": "fake"})
    )
    return out


# TTFT/DEC/CONC test pass / stop-early; the noise bar has its own test, so it is off here (CPU load made 2 ms sleeps jitter: VF-SG1)
TTFT = cell("speed", mode="ttft", facts=[10], reps=3, timing=True, max_noise=5.0)
DEC = cell(
    "speed",
    mode="decode",
    reps=2,
    timing=True,
    max_tokens=40,
    min_tokens=30,
    max_noise=5.0,
)
CONC = cell(
    "speed",
    mode="concurrent",
    n=3,
    timing=True,
    max_tokens=40,
    min_tokens=30,
    max_noise=5.0,
)


def test_ttft_reports_cold_and_warm_numbers():
    out = run(TTFT, Fake())
    assert out.status == "PASS", out.reasons
    m = {x["name"]: x for x in out.metrics}
    assert (
        m["ttft_cold_s"]["value"] > m["ttft_warm_s"]["value"]
        and m["ttft_cold_s"]["n"] >= 3
        and m["ttft_cold_s"]["ctx"] == 100
    )


@pytest.mark.parametrize(
    ("bug", "needle"),
    [("never_hits", "reported cached_tokens 0"), ("cold_cached", "was not cold")],
)
def test_ttft_catches_cache_engagement_defects(bug, needle):
    out = run(TTFT, Fake(**{bug: True}))
    assert out.status == "FAIL" and needle in " ".join(out.reasons), out.reasons


def test_a_noisy_machine_is_inconclusive_not_pass():
    class Jitter(Fake):
        calls = 0

        def handle(self, req):
            Jitter.calls += (
                1  # alternate fast and slow generations: the spread cannot luck out
            )
            return super().handle(req)

        def step(self):
            return 0.001 if Jitter.calls % 2 else 0.006

    out = run(
        cell(
            "speed",
            mode="decode",
            reps=2,
            max_reps=3,
            timing=True,
            max_tokens=40,
            min_tokens=30,
            max_noise=0.01,
        ),
        Jitter(),
    )
    assert out.status == "INCONCLUSIVE" and "noise" in out.reasons[0]


def test_decode_and_concurrent_pass_and_stopping_early_fails():
    assert run(DEC, Fake()).status == "PASS"
    out = run(CONC, Fake())
    assert out.status == "PASS" and any(
        m["name"] == "conc3_throughput_tps" for m in out.metrics
    )
    for c in (DEC, CONC):
        bad = run(c, Fake(stops_early=True))
        # the MODEL ended the reply: no rate to compare, never a FAIL of the engine
        assert bad.status == "INFRA" and "too few tokens" in " ".join(bad.reasons)


def test_speed_spec_lint():
    assert (
        executors.lint(cell("speed", mode="decode", timing=False)) != []
    )  # a speed cell must be timing
    assert (
        executors.lint(cell("speed", mode="ttft", timing=True)) != []
    )  # facts missing
    assert executors.lint(cell("speed", mode="concurrent", n=1, timing=True)) != []
    assert executors.lint(TTFT) == []


# ---------------------------------------------------------------- golden
DIG = cell(
    "golden",
    mode="digest",
    max_tokens=12,
    prompt=[{"name": "a", "text": "hello"}, {"name": "b", "facts": 10}],
)
LP = cell(
    "golden",
    mode="logprobs",
    k=3,
    max_kld=0.002,
    min_top1=0.999,
    window=[{"name": "w", "text": "some text"}],
)


@pytest.fixture
def gold(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_VERIFY_GOLDEN", str(tmp_path))
    monkeypatch.setattr(gd, "RECORD", False)
    return tmp_path


@pytest.mark.parametrize("c", [DIG, LP], ids=["digest", "logprobs"])
def test_without_a_golden_the_cell_proves_nothing(gold, c):
    out = run(c, Fake())
    assert (
        out.status == "INCONCLUSIVE"
        and "no golden" in out.reasons[0]
        and not list(gold.rglob("*.json"))
    )


@pytest.mark.parametrize("c", [DIG, LP], ids=["digest", "logprobs"])
def test_record_then_compare(gold, monkeypatch, c):
    monkeypatch.setattr(gd, "RECORD", True)
    assert run(c, Fake()).status == "INCONCLUSIVE"  # the recording run verified nothing
    monkeypatch.setattr(gd, "RECORD", False)
    assert run(c, Fake()).status == "PASS"


def test_a_changed_token_fails_the_digest_and_names_the_position(gold, monkeypatch):
    monkeypatch.setattr(gd, "RECORD", True)
    run(DIG, Fake())
    monkeypatch.setattr(gd, "RECORD", False)
    out = run(DIG, Fake(drift=True))
    assert out.status == "FAIL" and "position 3" in " ".join(out.reasons)


def test_a_shifted_distribution_fails_the_kld_bound(gold, monkeypatch):
    monkeypatch.setattr(gd, "RECORD", True)
    run(LP, Fake())
    monkeypatch.setattr(gd, "RECORD", False)
    out = run(LP, Fake(kl=True))
    assert out.status == "FAIL" and "KLD" in " ".join(out.reasons)


def test_a_golden_of_another_prompt_set_is_not_compared(gold, monkeypatch):
    monkeypatch.setattr(gd, "RECORD", True)
    run(LP, Fake())
    monkeypatch.setattr(gd, "RECORD", False)
    other = cell(
        "golden",
        mode="logprobs",
        k=3,
        max_kld=0.002,
        min_top1=0.999,
        window=[{"name": "w", "text": "different"}],
    )
    out = run(other, Fake())
    assert out.status == "INCONCLUSIVE" and "another prompt set" in out.reasons[0]


def test_an_existing_golden_is_never_overwritten(gold, monkeypatch):
    monkeypatch.setattr(gd, "RECORD", True)
    run(DIG, Fake())
    path = next(gold.rglob("*.json"))
    before = path.read_text()
    run(
        DIG, Fake(drift=True)
    )  # still recording mode: must compare (and fail), not overwrite
    assert path.read_text() == before


def test_kl_row_controls():
    a = [
        {"token_id": 0, "logprob": math.log(0.7)},
        {"token_id": 1, "logprob": math.log(0.2)},
    ]
    assert gd.kl_row(a, a) == (pytest.approx(0.0, abs=1e-9), True)
    b = [
        {"token_id": 1, "logprob": math.log(0.7)},
        {"token_id": 0, "logprob": math.log(0.2)},
    ]
    kl, same_top = gd.kl_row(a, b)
    assert kl > 0.3 and not same_top


def test_golden_spec_lint():
    assert executors.lint(cell("golden", mode="digest", prompt=[])) != []
    assert (
        executors.lint(
            cell(
                "golden",
                mode="logprobs",
                k=99,
                max_kld=1,
                min_top1=1,
                window=[{"name": "w", "text": "x"}],
            )
        )
        != []
    )
    assert (
        executors.lint(
            cell(
                "golden", mode="digest", prompt=[{"name": "a", "text": "x", "facts": 3}]
            )
        )
        != []
    )
    assert executors.lint(DIG) == [] and executors.lint(LP) == []


# ---------------------------------------------------------------- capmatrix
def test_capmatrix_groups_cover_every_row_and_run_rows_through_the_matrix_runner(
    monkeypatch,
):
    from yunshu_verify.executors import capmatrix as cm

    mod = cm.matrix_module()
    rows = mod.load_matrix()["rows"]
    assert set(cm.groups()) == {r["group"] for r in rows}
    seen = []

    def fake_run_row(cl, row):
        seen.append(row["id"])
        return {
            "status": "fail" if row["id"] == "stop_sequence" else "pass",
            "detail": "boom",
        }

    monkeypatch.setattr(mod, "run_row", fake_run_row)
    c = cell("capmatrix", group="core")
    out = run(c, Fake())
    assert out.status == "FAIL" and "stop_sequence: boom" in out.reasons[0]
    assert sorted(seen) == sorted(r["id"] for r in rows if r["group"] == "core")


def test_capmatrix_rows_needing_a_feature_are_na_without_it(monkeypatch):
    from yunshu_verify.executors import capmatrix as cm

    mod = cm.matrix_module()
    monkeypatch.setattr(
        mod, "run_row", lambda cl, row: {"status": "pass", "detail": "ok"}
    )
    out = run(
        cell("capmatrix", group="media"), Fake()
    )  # vision/audio rows, and the fake model declares no traits
    assert out.status == "N/A" and "every row" in out.reasons[0]
    out = run(cell("capmatrix", group="core"), Fake())
    assert out.status == "PASS" and set(out.evidence["rows"].values()) == {"pass"}


def test_capmatrix_lint():
    assert executors.lint(cell("capmatrix", group="nope")) != []
    assert executors.lint(cell("capmatrix", group="core")) == []
