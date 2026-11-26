"""Flash-Next recipes for TensorFold 1.3.4 and Splash 1.7.1 (2026-11-26 direction run had none: "Splash needs GGUF" was wrong, 1.7.1 serves
an MLX directory). CPU dry run of the launch recipes only; no path of this host is read."""

from __future__ import annotations

from tests.support.harness_path import use_harness

use_harness()
import bench_engines as be  # noqa: E402
import tfbench as tb  # noqa: E402


def _launch(engine, parallel=1, ctx=10240):
    return be.build_launch(
        engine, 18990, "/tmp/h", {}, ctx_tokens=ctx, parallel=parallel
    )


def _val(cmd, flag):
    return list(cmd)[list(cmd).index(flag) + 1]


def test_fn_tf_serves_the_flash_next_pack_with_its_own_drafter():
    cmd = _launch("fn-tf-1.3.4", parallel=4).cmd
    assert cmd[0] == be.TF_134_BIN and cmd[1] == "serve" and cmd[2] == be.FN_TF_MODEL
    assert _val(cmd, "--drafter") == be.FN_DRAFTER
    assert _val(cmd, "--parallel") == "4" and _val(cmd, "--context") == "10240"
    assert "--prompt-cache-disk" in cmd and "--no-thinking" in cmd
    # the 27B recipe is untouched
    c27 = _launch("tf-1.3.4").cmd
    assert c27[2] == be.TF_NATIVE_MODEL and _val(c27, "--drafter") == be.DRAFTER


def test_fn_splash_serves_the_flash_next_pack_through_model_dir():
    cmd = _launch("fn-splash-1.7.1", parallel=8).cmd
    assert _val(cmd, "--model") == be.FN_TF_REPO
    assert _val(cmd, "--model-dir") == be.FN_TF_MODEL
    assert _val(cmd, "--draft-model") == be.FN_DRAFTER
    assert _val(cmd, "--max-concurrent-requests") == "8"
    assert (
        _val(cmd, "--cached-states") == "exact" and _val(cmd, "--activations") == "bf16"
    )
    c27 = _launch("splash-1.7.1").cmd
    assert _val(c27, "--model-dir") == be.TF_NATIVE_MODEL
    assert _val(c27, "--draft-model") == be.DRAFTER


def test_the_new_engines_carry_honest_metadata():
    for eng in ("fn-tf-1.3.4", "fn-splash-1.7.1"):
        e = be.ENGINES[eng]
        assert e.expected_mode == "dflash" and e.weights == "different"
        assert be.served_model_dir(eng, "x") == be.FN_TF_MODEL
        assert "different weights" in be.weights_note(eng)
        assert be.required_paths(eng)


def test_engaged_mode_is_read_from_the_same_lines_as_the_27b_recipes():
    tf = "[tensorfold] serving X at http://127.0.0.1:1/v1 (sampling: a; drafts: DFlash2 (/d); context: 1)"
    assert be.detect_mode("fn-tf-1.3.4", tf) == "dflash"
    assert tb.engaged_spec_mode_line("fn-tf-1.3.4", tf)[0] == "dflash"
    assert (
        be.detect_mode("fn-splash-1.7.1", "x", '{"draft": {"model": "d"}}') == "dflash"
    )
    sp = "Decode cycles verify every row of the draft's block, so outputs repeat"
    assert tb.engaged_spec_mode_line("fn-splash-1.7.1", sp)[0] == "dflash"
    assert be.detect_mode("fn-tf-1.3.4", "nothing") is None
