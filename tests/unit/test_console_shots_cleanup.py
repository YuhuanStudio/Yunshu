"""A docs capture stopped by gpuq must terminate its detached server group."""

import os
import select
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_sigterm_does_not_leave_the_docs_server_running(tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text(
        """
import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path

root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('shots_runner', root / 'scripts/docs/console_shots_run.py')
shots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shots)
original_path = shots.Path
class TaskPath:
    home = staticmethod(Path.home)
    def __new__(cls, p):
        return Path(os.environ['HOME']) / 'capture' if str(p).endswith('docs-shots-home') else original_path(p)
shots.Path = TaskPath
real_popen = subprocess.Popen
shots.subprocess.Popen = lambda *a, **kw: real_popen(
    [sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True
)
def ready(proc):
    print(proc.pid, flush=True)
    threading.Event().wait()
shots.wait_ready = ready
shots.main('unused-model')
"""
    )
    proc = subprocess.Popen(
        [sys.executable, str(worker), str(ROOT)],
        env={**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(ROOT / "python")},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    child = None
    try:
        assert select.select([proc.stdout], [], [], 10)[0], (
            "capture did not launch its stub server"
        )
        line = proc.stdout.readline().strip()
        assert line.isdigit(), (
            line,
            proc.stderr.read() if proc.poll() is not None else "",
        )
        child = int(line)
        proc.terminate()
        proc.wait(timeout=5)
        state = subprocess.run(
            ["/bin/ps", "-o", "stat=", "-p", str(child)], capture_output=True, text=True
        ).stdout.strip()
        assert not state or state.startswith("Z"), (
            f"docs server {child} survived SIGTERM: {state}"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if child is not None:
            try:
                os.killpg(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
