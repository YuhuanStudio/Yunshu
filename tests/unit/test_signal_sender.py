"""The sender of a signal is written down, and the signal then does what it did before (B-605)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")

CHILD = """
import signal, sys, time
from pathlib import Path
from yunshu_common import signal_sender

def mine(*a):
    print("handled", flush=True)
    sys.exit(7)

if sys.argv[2] == "handler":
    signal.signal(signal.SIGTERM, mine)
assert signal_sender.watch(Path(sys.argv[1]), cache=Path(sys.argv[3]))
print("ready", flush=True)
time.sleep(30)
"""


@pytest.mark.parametrize(
    "kind,code,said", [("handler", 7, "handled"), ("default", -signal.SIGTERM, "")]
)
def test_it_records_and_then_behaves_as_before(tmp_path, kind, code, said):
    log = tmp_path / "who.log"
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(log), kind, str(tmp_path / "lib")],
        env={**os.environ, "PYTHONPATH": str(ROOT / "python")},
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline().strip() == "ready"
        child.send_signal(signal.SIGTERM)  # this test's own child
        out, _ = child.communicate(timeout=20)
    finally:
        if child.poll() is None:
            child.kill()
    assert child.returncode == code and out.strip() == said
    line = log.read_text()
    assert f"pid={child.pid} " in line and f"sender={os.getpid()} " in line
    assert "python" in line.lower()
