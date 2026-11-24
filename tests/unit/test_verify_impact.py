"""impact.classify: which models a change can affect; unknown paths fail closed to every model."""

from yunshu_verify import impact


def test_docs_tests_scripts_and_the_verify_tool_affect_no_model():
    imp = impact.classify(
        [
            "docs/guides/X.md",
            "tests/unit/test_a.py",
            "scripts/dev/gpuq.py",
            "python/yunshu_verify/cli.py",
            "README.md",
        ]
    )
    assert not imp.everything and not imp.models and not imp.needs_server_cells
    assert not imp.affects("qwen3.8-27b-oq4e-mtp")


def test_gateway_change_affects_no_dispatch_but_needs_the_server_cells():
    imp = impact.classify(["python/yunshu_gateway/routers/chat.py"])
    assert not imp.affects("gemma-4-e4b-it-bf16") and imp.needs_server_cells


def test_a_family_directory_affects_only_its_models():
    imp = impact.classify(["python/yunshu_engine/arch/qwen4/lane.py", "docs/a.md"])
    assert imp.affects("qwen3.8-flash-next-oq2.5e-mtp")
    assert not imp.affects("qwen3.8-27b-oq4e-mtp") and not imp.affects(
        "gemma-4-e4b-it-bf16"
    )


def test_engine_core_kernels_unknown_paths_and_no_diff_fail_closed():
    for names in (
        ["python/yunshu_engine/engine.py"],
        ["python/yunshu_engine/kernels/omlx/gdn_prework.py"],
        ["pyproject.toml"],
        ["python/yunshu_engine/arch/qwen4/__init__.py", "uv.lock"],
        [],
        None,
    ):
        assert impact.classify(names).affects("any-model")
