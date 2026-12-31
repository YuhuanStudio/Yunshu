"""Judge executed programs, with GPU names present as both code and passive data."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "gpu_guard_candidate",
    Path(__file__).resolve().parents[2] / "scripts/dev/gpu_guard_candidate.py",
)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


@pytest.mark.parametrize(
    "command",
    [
        "python tools/read_file.py scripts/research/bench_decode.py",
        'python tools/fetch.py https://github.com/ml-explore/mlx-vlm --text "mlx_vlm generate"',
        "python -c \"print('import mlx.core')\"",
        "python - <<'PY'\nprint('python scripts/research/bench_x.py')\nPY",
        "cat <<'PY' > /tmp/bench_x.py\nimport mlx.core as mx\nPY",
        "cat <<EOF\npython scripts/research/bench_x.py\nEOF\ngit status",
        "git commit -F - <<'MSG'\npython scripts/research/bench_x.py\nMSG",
        'git log --grep="python scripts/research/bench_x.py"',
        'printf "%s\\n" "uv run python scripts/research/bench_x.py"',
        'python tools/write.py --content "import mlx.core; mlx_vlm generate"',
        "python -m py_compile scripts/research/bench_x.py",
        "uv run --project /tmp/x --no-sync python tools/read.py --path bench_x.py",
        'echo "pytest -n 12"',
        "cat <<EOF\npytest -n 12\nEOF",
        "python -m pytest -n 1 tests/unit/test_x.py",
        'python -m pytest --override-ini "note=pytest -n 12" tests/unit/test_x.py',
        "ssh host 'python tools/read.py scripts/research/bench_x.py'",
        "git -c 'alias.gpu=!python bench_x.py' status",
        'python tools/show.py --note "pytest -n 12"',
        'echo "pkill python; git stash"',
        'python tools/show.py --note "mlx.core" --path /x/.venv/bin/python',
        "sh -c 'cat scripts/research/bench_x.py'",
        "python scripts/research/gaptable.py summary --root /x",
    ],
)
def test_passive_mentions_do_not_start_the_gpu(command):
    assert guard.verdict(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "env A=B uv run --project /tmp/x python scripts/research/bench_x.py",
        "nice -n 15 .venv/bin/python3 -m yunshu_cli serve --model m",
        "python -m mlx_vlm.generate --model m",
        "python -m mlx_lm.server --model m",
        "mlx_vlm generate --model m",
        "scripts/research/bench_x.py --model m",
        "python bench_x.py --note pytest",
        "python bench_x.py --out /tmp/gpuq/result.json",
        "python -c 'from mlx_lm import load; load(\"m\")'",
        "python -c 'import importlib; importlib.import_module(\"mlx.core\")'",
        "python - <<'PY'\nfrom mlx import core as mx\nPY",
        "python - <<-PY\n\timport mlx.core\n\tPY",
        "python <<< 'import mlx.core'",
        "python < scripts/research/bench_x.py",
        "python - < bench_x.py",
        "cat < bench_x.py | python -",
        "cat <<'PY' | python -\nimport mlx.core\nPY",
        "echo 'import mlx.core' | python -",
        "printf '%s\\n' 'import mlx.core' | python",
        'python -c \'import subprocess; subprocess.run(["python", "bench_x.py"])\'',
        "python -c 'exec(\"import mlx.core\")'",
        "python -c 'import runpy; runpy.run_path(\"scripts/research/bench_x.py\")'",
        "python -c 'import runpy; runpy.run_module(\"mlx_vlm.generate\")'",
        "ssh -o BatchMode=yes host 'python scripts/research/bench_x.py'",
        "git -c 'alias.gpu=!python scripts/research/bench_x.py' gpu",
        "git -c 'core.editor=python bench_x.py' commit",
        "eval 'python bench_x.py'",
        "find . -name x -exec python bench_x.py {} \\;",
        "printf x | xargs -n 1 python bench_x.py",
        "bash -lc 'python scripts/research/bench_x.py'",
        "bash <<'SH'\npython scripts/research/bench_x.py\nSH",
        'git commit -m "$(python scripts/research/bench_x.py)"',
        "echo `python scripts/research/bench_x.py`",
        "cat <(python scripts/research/bench_x.py)",
        "git log > >(python scripts/research/bench_x.py)",
        "cat <<EOF\n$(python scripts/research/bench_x.py)\nEOF",
        "cat <<'EOF'\njust text\nEOF\npython scripts/research/bench_x.py",
        "gpuq submit -- true; python scripts/research/bench_x.py",
        "python -m pytest -n12 tests/unit/test_x.py",
        "env A=B uv run python -m pytest -n auto tests/unit/test_x.py",
        "git status; nice -n 5 pkill -f x",
        "bash -c 'git stash pop'",
        "if true; then python scripts/research/bench_x.py; fi",
        "if python scripts/research/bench_x.py; then echo; fi",
        "while python scripts/research/bench_x.py; do :; done",
        "{ python scripts/research/bench_x.py; }",
        "f() { python scripts/research/bench_x.py; }; f",
        "coproc python scripts/research/bench_x.py",
        "caffeinate -i -t 600 python scripts/research/bench_x.py",
        "caffeinate -s python scripts/research/bench_x.py",
        "stdbuf -oL python scripts/research/bench_x.py",
        "setsid python scripts/research/bench_x.py",
        "gtimeout 10 python scripts/research/bench_x.py",
        "arch -arm64 python scripts/research/bench_x.py",
        "mlx_lm.generate --model x",
    ],
)
def test_executed_gpu_starts_and_existing_process_guards_stay_blocked(command):
    assert guard.verdict(command)


@pytest.mark.parametrize(
    "command",
    [
        "gpuq submit -- python bench_x.py",
        "GPUQ_DIR=/tmp/q scripts/dev/gpuq run -- python -c 'import mlx.core'",
        "scripts/dev/m3run -- python -m pytest -n 12 tests/unit",
        "python scripts/dev/gpuq.py submit -- python bench_x.py",
        "python bench_x.py --help",
    ],
)
def test_executed_queue_or_documented_help_passes(command):
    assert guard.verdict(command) is None


def test_hook_protocol_blocks_only_bash_gpu_starts(monkeypatch, capsys):
    for tool, command, expected in [
        ("Bash", "python bench_x.py", 2),
        ("Bash", "cat bench_x.py", 0),
        ("Read", "python bench_x.py", 0),
    ]:
        monkeypatch.setattr(
            sys,
            "stdin",
            io.StringIO(
                json.dumps({"tool_name": tool, "tool_input": {"command": command}})
            ),
        )
        assert guard.main() == expected
    assert "GPU work must go through gpuq" in capsys.readouterr().err
