"""The 2026-11-24 competitor re-pin: Splash 1.7.1, TensorFold 1.3.4, oMLX 0.8.3 and llama.cpp b12651 as extra engines that
mirror their predecessors, mlx-vlm 0.8.0 bumped in place. Launch flags were checked against each release's --help."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.support.harness_path import use_harness

use_harness()
import bench_engines as be  # noqa: E402
import fullcmp_audit_manifest as fam  # noqa: E402
import fullcmp_manifest as fm  # noqa: E402

PRED = {
    "tf-1.3.4": "tf-1.2.1",
    "splash-1.7.1": "splash-1.5.0",
    "omlx-0.8.3": "omlx-0.7.3",
    "llama-cpp-b12651": "llama-cpp-b12061",
}


def _launch(engine, parallel=1):
    return be.build_launch(engine, 18990, "/tmp/h", {}, parallel=parallel)


def _arg(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_splash_171_runs_every_stream_of_the_cell_with_exact_cached_states():
    for n in (1, 2, 4, 8):
        cmd = _launch("splash-1.7.1", n).cmd
        assert _arg(cmd, "--max-concurrent-requests") == str(n)
        assert _arg(cmd, "--cached-states") == "exact"
    cmd = _launch("splash-1.7.1").cmd
    assert cmd[0] == be.SPLASH_PY_171 and cmd[1] == be.SPLASH_LAUNCHER_171
    assert "--persistent-cache" in cmd and _arg(cmd, "--kv-format") == "bf16"
    assert _arg(cmd, "--draft-model") == be.DRAFTER
    # 1.5.0 keeps its launch (no flag of 1.7.1)
    old = _launch("splash-1.5.0", 4).cmd
    assert "--max-concurrent-requests" not in old and "--cached-states" not in old
    assert old[0] == be.SPLASH_PY_150


def test_splash_171_runs_with_the_neural_engine_ffn_split_off_and_150_does_not():
    """wiring smoke 2026-11-24: 1.7.1 exits at start in ane_ffn_set_up ('cannot retain a KV page of an unallocated extent'); the split is worth
    3.6% of a prefill layer, so --disable-ane is the launch. 1.5.0 keeps its launch."""
    assert (
        "--disable-ane"
        in be.build_launch("splash-1.7.1", 18990, "/tmp/h", {}, ctx_tokens=1024).cmd
    )
    assert (
        "--disable-ane"
        not in be.build_launch("splash-1.5.0", 18990, "/tmp/h", {}, ctx_tokens=1024).cmd
    )
    assert (
        _arg(
            be.build_launch("splash-1.7.1", 18990, "/tmp/h", {}, ctx_tokens=1024).cmd,
            "--max-context",
        )
        == "1024"
    )


def test_splash_171_runs_its_lossless_configuration():
    """--activations auto rounds activations to 8 bits on M5 and --verify-rows auto lets greedy outputs differ run to run (the engine's own help):
    the compared configuration is bf16 activations and every row verified, like oMLX with A8 off."""
    cmd = be.build_launch("splash-1.7.1", 18990, "/tmp/h", {}).cmd
    assert _arg(cmd, "--activations") == "bf16" and _arg(cmd, "--verify-rows") == "all"
    old = be.build_launch("splash-1.5.0", 18990, "/tmp/h", {}).cmd
    assert "--activations" not in old and "--verify-rows" not in old


def test_the_splash_171_per_request_line_is_matched_by_its_acceptance_evidence():
    import re

    import fullcmp_engaged_merge as fem

    pat = fem.ADD["splash-1.7.1"][0]["pattern_or_path"]
    line = "05:45:39 Done \u00b7 request 1 \u00b7 input 15 \u00b7 cached 0 \u00b7 output 10 \u00b7 TTFT 0.0s \u00b7 119.8 tok/s \u00b7 4.5 tok/cycle"
    m = re.search(pat, line)
    assert m and m.group("tpc") == "4.5" and m.group("prompt") == "15"
    assert re.search(
        fem.ADD["splash-1.5.0"][0]["pattern_or_path"],
        line.replace("request 1 \u00b7 ", ""),
    )


def test_the_concurrency_flag_of_every_repinned_engine_is_declared():
    for eng in ("splash-1.7.1", "tf-1.3.4", "omlx-0.8.3", "llama-cpp-b12651"):
        assert eng in be.PARALLEL_FLAG, eng


def test_tensorfold_134_turns_the_disk_prompt_cache_on_and_121_does_not():
    new, old = _launch("tf-1.3.4", 2).cmd, _launch("tf-1.2.1", 2).cmd
    assert _arg(new, "--prompt-cache-disk").endswith("tf-prompt-cache")
    assert "--prompt-cache-disk" not in old
    assert new[0] == be.TF_134_BIN and _arg(new, "--parallel") == "2"
    assert _arg(new, "--drafter") == be.DRAFTER

    # everything else is the predecessor's launch
    def strip(c):
        return [
            x
            for x in c
            if x not in ("--prompt-cache-disk",) and "tf-prompt-cache" not in x
        ]  # noqa: E731

    assert strip(new)[1:] == old[1:]


def test_omlx_083_writes_the_version_3_settings_with_a8_off_and_dflash_on():
    launch = _launch("omlx-0.8.3", 4)
    assert launch.cmd[0] == be.OMLX_BIN_083
    (path,) = [p for p in launch.files if p.endswith("model_settings.json")]
    doc = json.loads(launch.files[path])
    assert doc["version"] == 3
    (settings,) = doc["models"].values()
    assert (
        settings["dflash_enabled"] is True and settings["a8_prefill_enabled"] is False
    )
    assert settings["mtp_enabled"] is False
    assert launch.flags["a8_prefill_enabled"] is False
    # the 0.7.4.dev1 file is unchanged (version 2)
    old = _launch("omlx-0.7.4.dev1")
    (p2,) = [p for p in old.files if p.endswith("model_settings.json")]
    assert json.loads(old.files[p2])["version"] == 2


def test_llama_b12651_runs_the_dflash2_graph_with_the_dflash2_gguf_and_b12061_keeps_mtp():
    new, old = _launch("llama-cpp-b12651", 4).cmd, _launch("llama-cpp-b12061", 4).cmd
    assert new[0] == be.LLAMA_BIN_B12651 and _arg(new, "-np") == "4"
    assert (
        _arg(new, "--spec-type") == "draft-dflash2"
        and _arg(new, "-md") == be.DFLASH_GGUF
    )
    assert _arg(new, "--spec-draft-n-max") == "7"  # GGUF dflash.block_size 8
    assert _arg(old, "--spec-type") == "draft-mtp" and _arg(old, "-md") == be.GGUF_MTP
    assert _launch("llama-cpp-b12651").probe == "/props"
    assert be.launched_gguf_files("llama-cpp-b12651") == [be.GGUF, be.DFLASH_GGUF]
    assert (
        Path(be.DFLASH_GGUF).name in be.GGUF_SHA256
        and Path(be.DFLASH_GGUF).name in be.GGUF_QUANT
    )
    assert be.ENGINES["llama-cpp-b12651"].expected_mode == "dflash"


def test_mlx_vlm_is_the_080_venv_with_dflash_and_apc():
    launch = _launch("mlx-vlm-server")
    assert launch.cmd[0] == be.MLXVLM_PY_080 and "mlx-vlm-0.8.0" in be.MLXVLM_PY_080
    assert launch.env["APC_ENABLED"] == "1"
    assert _arg(launch.cmd, "--draft-kind") == "dflash"
    assert be.STATIC_VERSIONS["mlx-vlm-server"][0] == "0.8.0"


def test_every_repinned_engine_is_wired_in_the_harness_tables():
    for new in PRED:
        assert (
            new in be.ENGINES
            and new in be.MANIFEST_ENGINES
            and new in be.STATIC_VERSIONS
        )
        assert new in fm.ENGINES and new in fm.ENGINE_PERF
        assert new in fm.EXTRA_ENGINES and fm.CUT_MIRROR[new] == PRED[new]
        assert (
            new in fam.EXPECTED_MODE_PROBE
            and new in fam.WEIGHT_GROUP
            and new in fam.INSTALL
        )
        assert fam.WEIGHT_GROUP[new] == fam.WEIGHT_GROUP[PRED[new]]
        # a launched file exists check is by path only: the paths are on the Micron install root
        assert fam.INSTALL[new].startswith(fam.COMP2)
        if new != "llama-cpp-b12651":  # b12651 runs DFlash2, its predecessor MTP
            assert be.ENGINES[new].expected_mode == be.ENGINES[PRED[new]].expected_mode
    assert fam.EXPECTED_MODE_PROBE["tf-1.3.4"]["expected_mode"] == "dflash"
    assert fam.EXPECTED_MODE_PROBE["llama-cpp-b12651"]["expected_mode"] == "dflash"


def test_the_detect_mode_of_each_repinned_engine_matches_its_predecessor():
    logs = {
        "tf-1.3.4": "[tensorfold] serving X at http://127.0.0.1:1/v1 (sampling: a; drafts: DFlash2 (/d); context: 1)",
        "omlx-0.8.3": "omlx.engine_pool - INFO - DFlash enabled for M as a batched drafter, draft=/d",
    }
    for eng, log in logs.items():
        assert be.detect_mode(eng, log) == be.ENGINES[eng].expected_mode, eng
    ll = (
        "0.01.753.195 I common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dflash2'\n"
        "slot 0 | task 1 | draft acceptance = 0.75 (    3 accepted /     4 generated)"
    )
    assert be.detect_mode("llama-cpp-b12651", ll) == "dflash"
    # /props reads speculative.types "none" on this build while the drafter runs: it is not evidence either way
    assert (
        be.detect_mode("llama-cpp-b12651", ll, '{"speculative.types":"none"}')
        == "dflash"
    )
    assert be.detect_mode("llama-cpp-b12651", "nothing drafted") is None


# 2026-11-26 direction run: all 4 llama.cpp jobs died at server start with "expected spec mode 'dflash', engaged None": the start
# check wanted a per-request 'draft acceptance' line before any request had been served. Real b12651 start lines (log of job
# fullcmp1126d-llama-cpp-b12651-A):
B12651_START = (
    "0.01.597.520 I common_speculative_init_result: loading draft model '/m/Qwen3.8-27B-DFlash2-Q8_0.gguf'\n"
    "0.01.753.195 I common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dflash2'\n"
    "0.01.753.196 I common_speculative_impl_draft_dflash: - n_max=7, n_min=0, p_min=0.00\n"
    "0.01.770.234 I srv  server_on_li: listening on http://127.0.0.1:18992\n"
)
B12651_DRAFTED = "0.17.294.519 I slot print_timing: id  0 | task 0 | draft acceptance = 0.50000 (    7 accepted /    14 generated), mean len =  4.50\n"


def test_b12651_startup_check_accepts_the_wiring_line_and_the_final_check_needs_a_drafted_reply():
    assert be.detect_mode("llama-cpp-b12651", B12651_START, final=False) == "dflash"
    be.check_engaged("llama-cpp-b12651", "dflash")
    # no request served yet: the final check refuses (fail closed), the start check does not
    assert be.detect_mode("llama-cpp-b12651", B12651_START) is None
    assert be.detect_mode("llama-cpp-b12651", B12651_START + B12651_DRAFTED) == "dflash"
    zero = B12651_START + "draft acceptance = 0.0 (0 accepted / 0 generated)\n"
    assert be.detect_mode("llama-cpp-b12651", zero) is None


def test_b12651_a_server_that_wired_another_implementation_is_never_dflash():
    mtp = B12651_START.replace("draft-dflash2", "draft-mtp")
    assert be.detect_mode("llama-cpp-b12651", mtp, final=False) is None
    assert be.detect_mode("llama-cpp-b12651", "listening", final=False) is None


def test_the_srv_startup_check_passes_final_false_to_the_detector(tmp_path):
    import tfbench

    class S:
        engine = "llama-cpp-b12651"
        probe = None
        log = tmp_path / "server.log"

        def evidence_log(self):
            return B12651_START, 0

        def probe_text(self):
            return '{"speculative.types":"none"}'

        _is_yunshu = staticmethod(lambda e: False)

    s = S()
    tfbench.Srv.verify_spec_mode(s)  # startup: no request yet
    assert s.engaged_spec_mode == "dflash"
    with pytest.raises(RuntimeError, match="expected spec mode 'dflash', engaged None"):
        tfbench.Srv.verify_spec_mode(s, final=True)


def test_the_new_rows_equal_the_predecessor_rows_but_for_engine_and_version():
    rows, _meta = fm.build_rows()
    by = {r["id"]: r for r in rows}
    for new, old in PRED.items():
        for r in (r for r in rows if r["engine"] == new):
            pr = by[r["id"].replace(new, old)]
            drop = {"id", "engine", "engine_version", "reason", "status", "est_gpu_min"}
            assert {k: v for k, v in r.items() if k not in drop} == {
                k: v for k, v in pr.items() if k not in drop
            }, r["id"]


def test_the_method_text_states_every_splash_deviation_from_its_defaults():
    from yunshu_verify import publicdata

    m = publicdata.FULLCMP_METHOD
    for need in (
        "--disable-ane",
        "3.6%",
        "bf16 activations",
        "every draft row verified",
        "int8 cached states",
    ):
        assert need in m, need
