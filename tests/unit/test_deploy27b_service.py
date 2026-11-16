"""No launchd job may be killed merely because it has the product label."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "deploy_service",
    Path(__file__).resolve().parents[2] / "scripts/research/deploy27b_service.py",
)
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)


def test_owned_pid_requires_our_executable():
    assert (
        service.require_owned(
            "program = /Volumes/P5Plus/test/bin/python\n pid = 4321\n",
            Path("/Volumes/P5Plus/test/bin/python"),
        )
        == 4321
    )
    with pytest.raises(RuntimeError):
        service.require_owned(
            "program = /usr/bin/python\n pid = 4321\n",
            Path("/Volumes/P5Plus/test/bin/python"),
        )
    with pytest.raises(RuntimeError):
        service.require_owned(
            "program = /Volumes/P5Plus/test/bin/python\n",
            Path("/Volumes/P5Plus/test/bin/python"),
        )


def test_submitted_job_uses_isolated_plist_without_changing_user_home():
    job = {
        "Label": service.LABEL,
        "ProgramArguments": ["/test/python", "-m", "yunshu_cli", "serve"],
        "WorkingDirectory": "/Volumes/P5Plus/test/home",
        "EnvironmentVariables": {"HOME": "/Volumes/P5Plus/test/home", "PATH": "/bin"},
        "StandardOutPath": "/Volumes/P5Plus/test/server.log",
        "StandardErrorPath": "/Volumes/P5Plus/test/server.log",
    }
    args = service.submit_args(job)
    assert args[:3] == ["submit", "-l", service.LABEL]
    assert args[args.index("--") + 1 :][:2] == ["/test/python", "-c"]
    code = args[-1]
    assert "os.chdir" in code and "os.execve" in code
    assert "/Volumes/P5Plus/test/home" in code
    assert "'-m', 'yunshu_cli', 'serve'" in code
    assert "os.environ" not in code
    assert "-o" not in args and "-e" not in args
    assert "os.open" in code and "os.dup2" in code


def test_owned_inactive_job_can_be_cleaned_up_without_signalling_a_pid():
    state = "program = /Volumes/P5Plus/isolated/bin/python\n state = spawn scheduled\n"
    assert (
        service.require_owned_job(state, Path("/Volumes/P5Plus/isolated/bin/python"))
        is None
    )
    with pytest.raises(RuntimeError):
        service.require_owned_job(state, Path("/somebody/else/bin/python"))


def test_plist_lives_off_the_noowners_volume():
    # launchd answers "Bootstrap failed: 5: Input/output error" for a plist on the
    # P5Plus (noowners) volume; the plist must be written to a private temp dir.
    source = (
        Path(__file__).resolve().parents[2] / "scripts/research/deploy27b_service.py"
    ).read_text()
    assert 'tempfile.mkdtemp(prefix="deploy27b-plist-")' in source
    assert "Library/LaunchAgents" not in source
    assert "shutil.rmtree(plist_dir" in source
    assert '"StandardOutPath": str(plist_dir / "server.log")' in source
    assert '"StandardOutPath": str(root' not in source


def test_wait_unloaded_tolerates_our_own_lingering_job_only():
    from types import SimpleNamespace as NS

    ours = NS(returncode=0, stdout="program = /iso/bin/python\n")
    gone = NS(returncode=113, stdout="")
    seq = iter([ours, ours, gone])
    service.wait_unloaded(
        lambda *a: next(seq), "t", Path("/iso/bin/python"), sleep=lambda s: None
    )
    other = NS(returncode=0, stdout="program = /somebody/else\n")
    with pytest.raises(RuntimeError, match="another service"):
        service.wait_unloaded(
            lambda *a: other, "t", Path("/iso/bin/python"), sleep=lambda s: None
        )
    with pytest.raises(RuntimeError, match="still loaded"):
        service.wait_unloaded(
            lambda *a: ours,
            "t",
            Path("/iso/bin/python"),
            timeout=0,
            sleep=lambda s: None,
        )
