"""multimodel_shots_when_up.py fails closed: screenshots of a half-loaded engine are not evidence, and the job
streams progress (gpuq kills a job silent for 10 minutes; the 11-27 after half died of that)."""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "shots_when_up", ROOT / "scripts/research/multimodel_shots_when_up.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Engine(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        body = (
            {"status": "ok"}
            if self.path == "/health"
            else {"models": [{"loaded": True}, {"loaded": True}]}
        )
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *a):
        pass


def test_half_loaded_engine_is_a_failure_not_screenshots(tmp_path, capsys, monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), _Engine)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    mod = _load()
    monkeypatch.setattr(
        "sys.argv",
        [
            "x",
            "--tree",
            str(tmp_path),
            "--out",
            str(tmp_path / "o"),
            "--tag",
            "t",
            "--engine",
            f"http://127.0.0.1:{srv.server_port}",
            "--want-models",
            "6",
            "--warm-s",
            "0",
            "--load-wait-s",
            "1",
        ],
    )
    try:
        assert mod.main() == 1
    finally:
        srv.shutdown()
    assert "FAIL only 2/6 models loaded" in capsys.readouterr().out


def test_job_script_streams_the_capture_to_the_queue_log():
    sh = (ROOT / "scripts/research/multimodel_console_job.sh").read_text()
    assert "| tee" in sh and "PIPESTATUS" in sh and "tail -12" not in sh
