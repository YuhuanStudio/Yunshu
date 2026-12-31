import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(params=["gpu_guard", "gpu_guard_candidate"])
def guard(request):
    spec = importlib.util.spec_from_file_location(
        request.param,
        Path(__file__).resolve().parents[2] / f"scripts/dev/{request.param}.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_direct_gpu_work_is_blocked(guard):
    for cmd in (
        "uv run --no-sync python - <<EOF\nimport mlx.core as mx\nEOF",
        'python3 -c "import mlx.core as mx; print(1)"',
        ".venv/bin/python -m yunshu_cli serve --model m --port 18990",
        "uv run python scripts/research/memory_ab.py --arm a=b",
        "/x/rapid-mlx/.venv/bin/python -m rapid_mlx.cli serve m",
        "git status; uv run python scripts/research/memory_ab.py --arm a=b",
        "cd x && python3 - <<'EOF'\nimport mlx.core as mx\nEOF",
        # the verify scripts load a real model when its path exists (a Haiku ran one outside gpuq, 11-09)
        "uv run python scripts/verify/verify_batch_api.py",
        ".venv/bin/python scripts/regression.py --tier smoke",
    ):
        assert guard.verdict(cmd), cmd


def test_gpuq_tests_and_reads_pass(guard):
    for cmd in (
        "scripts/dev/gpuq submit --label x -- .venv/bin/python scripts/research/memory_ab.py",
        "uv run pytest tests/unit/test_memory_census.py -q",
        "uv run python -m py_compile scripts/research/memory_ab.py",
        'grep -rn "import mlx" python/',
        "sed -n 1,40p scripts/research/process_memory.py",
        "git log --oneline -3",
        "/usr/bin/python3 tools/watchdog.py check; git diff main -- scripts/research/tfbench.py",
    ):
        assert guard.verdict(cmd) is None, cmd


def test_pattern_kills_are_blocked(guard):
    # A pattern kill reaches processes this session did not start; only PIDs may be killed.
    blocked = (
        "pk" + "ill -f x",
        "cd x && kill" + "all python3",
        "nice -n 5 pk" + "ill y",
    )
    for cmd in blocked:
        assert guard.verdict(cmd), cmd
    assert guard.verdict("kill 12345") is None
    stash = "git st" + "ash"
    for cmd in (
        stash,
        stash + " -q",
        "git -C ../wt st" + "ash push",
        "cd x && " + stash + " pop",
    ):
        assert guard.verdict(cmd), cmd
    assert guard.verdict(stash + " list") is None
    assert guard.verdict("grep pk" + "ill notes.md") is None


def test_cpu_report_tools_pass_but_their_gpu_actions_do_not(guard):
    # gapboard reads finished results and gaptable summary only tabulates them (no MLX); gaptable run times engines
    assert (
        guard.verdict("python3 scripts/research/gaptable.py summary --root /x") is None
    )
    assert (
        guard.verdict(".venv/bin/python scripts/research/gapboard.py --out /x.md")
        is None
    )
    assert guard.verdict("python3 scripts/research/gaptable.py run --cells 1")


def test_git_path_arguments_are_not_a_run(guard):
    # "python" is a directory and the research script a path: nothing is executed
    for cmd in (
        "git commit -q -F /tmp/m -- python tests/unit/test_x.py scripts/research/reload_census.py",
        "git add python scripts/research/bench_x.py",
        "git -C ../wt diff main -- python scripts/research/soak_y.py 2>&1",
    ):
        assert guard.verdict(cmd) is None, cmd


def test_git_that_runs_something_is_still_blocked(guard):
    run = "python scripts/research/memory_ab.py"
    for cmd in (
        f"git bisect run {run}",
        f'git commit -m "$({run})"',
        f"git status & {run}",
        f"git status && {run}",
        f"git status | {run}",
        "git add scripts/research/memory_ab.py; python scripts/research/memory_ab.py",
    ):
        assert guard.verdict(cmd), cmd


def test_git_with_a_heredoc_or_process_substitution_is_not_exempt(guard):
    run = "python scripts/research/memory_ab.py"
    for cmd in (
        f"git commit -F - <<'EOF'\nmsg\nEOF\n{run}",
        f"git add a && cat <<EOF\nx\nEOF\n{run}",
        f"git log > >({run})",
    ):
        assert guard.verdict(cmd), cmd
