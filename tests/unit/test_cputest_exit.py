"""CPU test wrapper must reject a pytest run that only skips."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_all_skipped_is_not_a_pass(tmp_path):
    test = tmp_path / "test_skip.py"
    test.write_text(
        "import pytest\n@pytest.mark.skip(reason='Metal')\ndef test_metal(): pass\n"
    )
    result = subprocess.run(
        [
            str(ROOT / "scripts/dev/cputest"),
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            str(test),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": str(tmp_path)},
    )
    assert result.returncode == 5
    assert result.stdout.splitlines()[-1] == "0 ran, 1 skipped: this is not a pass"


def test_a_signal_to_the_wrapper_ends_the_tests(tmp_path):
    mark = tmp_path / "pid"
    test = tmp_path / "test_long.py"
    test.write_text(
        "import os, time, pathlib\n"
        f"def test_long():\n    pathlib.Path({str(mark)!r}).write_text(str(os.getpid()))\n    time.sleep(60)\n"
    )
    run = subprocess.Popen(
        [
            str(ROOT / "scripts/dev/cputest"),
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            str(test),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "HOME": str(tmp_path)},
    )
    for _ in range(300):
        if mark.exists() and mark.read_text():
            break
        time.sleep(0.1)
    pid = int(mark.read_text())
    run.send_signal(signal.SIGTERM)
    assert run.wait(20) != 0
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError("the tests went on without their wrapper")
