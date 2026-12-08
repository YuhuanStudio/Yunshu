import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts/research" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


qe = _load("quant_eval")
qc = _load("quant_compare")


def test_extract_choice_takes_the_last_statement():
    assert (
        qe.extract_choice(
            "maybe the answer is B, but actually The answer is (D).", "ABCD"
        )
        == "D"
    )
    assert qe.extract_choice("Answer: **C**", "ABCD") == "C"
    assert qe.extract_choice("no verdict", "ABCD") is None
    assert qe.extract_choice("The answer is J", "ABCDEFGHIJ") == "J"


def test_extract_number():
    assert qe.extract_number("so #### 1,234") == "1234"
    assert qe.extract_number("it costs $18.50 total.") == "18.5"
    assert qe.extract_number("#### 18.0") == "18"
    assert qe.extract_number("none") is None


def test_wilson_contains_the_point_and_shrinks():
    lo, hi = qe.wilson(250, 500)
    assert lo < 0.5 < hi and 0.08 < hi - lo < 0.10
    assert qe.wilson(0, 0) == (0.0, 1.0)


def test_niah_roundtrip():
    prompt, codes = qe.build_niah("lorem ipsum dolor\n" * 2000, 20000, 5, 1)
    assert len(codes) == 5 and all(f"is {c}." in prompt for c in codes.values())
    reply = "\n".join(f"{n}: {c}" for n, c in list(codes.items())[:3])
    assert qe.score_niah(reply, codes) == 3


def test_humaneval_runner():
    row = {"test": "def check(f):\n    assert f(2) == 4\n", "entry_point": "dbl"}
    assert qe.run_humaneval_case("def dbl(x):\n    return x * 2\n", row)
    assert not qe.run_humaneval_case("def dbl(x):\n    return x\n", row)
    assert not qe.run_humaneval_case(
        "def dbl(x):\n    while True: pass\n", row, timeout=1
    )


def test_extract_code_and_sampling():
    assert qe.extract_code("x\n```python\nprint(1)\n```\ny") == "print(1)\n"
    assert (
        qe.sample_ids(100, 10) == qe.sample_ids(100, 10)
        and len(set(qe.sample_ids(100, 10))) == 10
    )


def test_paired_acc_and_mcnemar():
    a = [{"id": i, "correct": 1 if i < 70 else 0} for i in range(100)]
    b = [{"id": i, "correct": 1 if i < 60 else 0} for i in range(100)]
    r = qc.paired_acc(a, b)
    assert (
        r["n"] == 100
        and abs(r["diff"] + 0.10) < 1e-9
        and r["a_only"] == 10
        and r["b_only"] == 0
    )
    assert r["ci95"][1] < 0 and r["mcnemar_p"] < 0.01
    assert qc.mcnemar_p(0, 0) == 1.0


def test_kld_of_identical_windows_is_zero(tmp_path):
    ids = np.tile(np.arange(4, dtype=np.int32), (6, 1))
    lp = np.log(np.full((6, 4), 0.2, dtype=np.float32))
    for d in ("r", "a"):
        (tmp_path / d).mkdir()
        np.savez(
            tmp_path / d / "w.npz",
            ids=ids,
            lp=lp,
            next_lp=np.zeros(6, np.float32),
            tokens=np.zeros(6, np.int32),
        )
    s = qc.metrics.summarize(qc.load_dir(tmp_path / "r"), qc.load_dir(tmp_path / "a"))
    assert s["kld_mean"] < 1e-9 and s["top1"] == 1.0
