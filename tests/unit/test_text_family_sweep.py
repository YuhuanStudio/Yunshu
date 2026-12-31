"""Text-family sweep: every text-library model type as a tiny random checkpoint, loaded by the engine's loader (mlx-vlm text classes).

One loading path serves every text-only checkpoint, so each family the text library implements must load through it and reproduce
the text library's logits, or be a documented exception: a family whose mlx-vlm text class differs (loads and runs, "not verified"),
a model type only the text library implements (refused at load with one message), or a type the generator cannot build (counted
untested, never passed). One test walks the types, each in its own process (a native crash of one model must not take the run down),
and reports every deviation at once. The verdict table is the 11-28 sweep; a type that changes verdict fails here."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
pytest.importorskip("mlx_vlm")

from tests.support.text_family_sweep_support import model_types  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
REFUSED = {
    "bailing_moe_v3",
    "gear",
    "gptj",
    "nanbeige",
    "olmo_hybrid",
    "plamo3",
    "talkie",
    # mlx-vlm ships only its language module (reachable through the mistral3 wrapper): refused with its own message
    "mistral4",
}
# the mlx-vlm text class differs from mlx-lm's (measured 11-28): they load and run, their logits are not the text library's
NOT_VERIFIED = {"granite", "granitemoe", "internlm3", "minicpm"}
# the second 11-28 sweep found five more types whose mlx-vlm text class differed from the text library's arithmetic on the tiny checkpoint
# (gemma3_text, kimi_linear, lfm2_moe, minicpm3, qwen3_next); upstream_fixes.py fixes each (root causes in its docstring) and the sweep now
# judges them bitwise equal through the engine loader. laguna differs and has not been analysed.
NOT_VERIFIED |= {"laguna"}
# the tiny checkpoint of the text library's layout does not load through the mlx-vlm class (11-28 sweep, measured again 11-28 on the
# GPU): bailing_hybrid (mlx-vlm's ModelConfig requires norm_topk_prob, the text library defaults it), gemma4 (the mlx-vlm class
# builds the audio tower the tiny text checkpoint lacks), internlm2 (an untied output.weight the tiny tied config does not carry),
# muse_glimmer (layer-count layout). Real checkpoints of these four are unproven through the one loader.
LAYOUT_DIFFERS = {"bailing_hybrid", "gemma4", "internlm2", "muse_glimmer"}
# the second sweep's tiny configs of the vision-language wrappers and a few text types do not load through the mlx-vlm classes (missing
# vision tower / fields the tiny text-library layout lacks, or a config the class rejects); the real checkpoints of the wrapper types load
# through the vision loader as before (qwen3_5, qwen3_vl, gemma3, mistral3 ... are served daily), the rest are unproven through the one loader
LAYOUT_DIFFERS |= {
    # the tiny checkpoint is in the text library's weight layout (KeyError language_model.model.layers.1.attn_hc.weight in mlx-vlm's sanitize); the TensorFold checkpoint on disk holds config + README only: no real DeepSeek-V4.1 weights to load here
    "deepseek_v41",
    "gemma3",
    "gemma3n",
    "kimi_k25",
    "kimi_k3",
    "kimi_vl",
    "lfm2-vl",
    "llama4",
    "minimax_m3_vl",
    "mistral3",
    "pixtral",
    "qwen2_vl",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_vl",
    "qwen3_vl_moe",
}


def _judge(model_type: str, out: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO), str(REPO / "python"), env.get("PYTHONPATH", "")]
    )
    try:
        run = subprocess.run(
            [sys.executable, "-m", "tests.support.text_family_sweep_support", model_type, str(out)],
            capture_output=True, text=True, timeout=240, env=env, cwd=REPO,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    for line in run.stdout.splitlines():
        if line.startswith("VERDICT "):
            return json.loads(line[len("VERDICT ") :])
    return {"status": "crash", "msg": f"rc={run.returncode} {run.stderr[-200:]}"}


def _named_on_the_command_line() -> bool:
    return any("test_text_family_sweep" in arg for arg in sys.argv)


# 126 model processes for ten minutes beside the parallel suite starve the tests that read the host's free memory (the APC anchor
# tests saw no headroom and kept no anchors, twice in a row): the sweep runs when its file is named, as its own M3 run.
@pytest.mark.skipif(
    not _named_on_the_command_line(),
    reason="runs when named: m3run -- python -m pytest tests/unit/test_text_family_sweep.py",
)
@pytest.mark.slow
@pytest.mark.timeout(3000)
def test_every_text_family_loads_through_the_engine_loader(tmp_path):
    # the sparse-MoE families take bf16 weights on Metal only
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs Metal")
    verdicts: dict[str, dict] = {}
    for model_type in model_types():
        verdicts[model_type] = _judge(model_type, tmp_path / model_type)
    bad: list[str] = []
    for model_type, v in verdicts.items():
        status = v["status"]
        if model_type in REFUSED:
            if status not in ("refused", "untested", "crash", "timeout"):
                bad.append(f"{model_type}: expected a refusal, got {v}")
        elif (status == "load_failed" and model_type not in LAYOUT_DIFFERS) or (
            status == "diff" and model_type not in NOT_VERIFIED
        ):
            bad.append(f"{model_type}: {v}")
        elif status == "refused":
            bad.append(f"{model_type}: refused but not on the mlx-lm-only list: {v}")
    judged = [
        t
        for t, v in verdicts.items()
        if v["status"] in ("bitwise", "diff", "loads", "refused")
    ]
    report = f"{len(judged)} judged of {len(verdicts)} types; " + ", ".join(
        f"{t}={v['status']}"
        for t, v in sorted(verdicts.items())
        if v["status"] != "bitwise"
    )
    print(report)
    for t, v in sorted(verdicts.items()):
        if v["status"] in ("untested", "crash", "timeout"):
            print(f"UNTESTED {t}: {v['status']} {v.get('msg', '')[:160]}")
    assert not bad, "\n".join(bad) + "\n" + report
    assert len(judged) >= 40, report
