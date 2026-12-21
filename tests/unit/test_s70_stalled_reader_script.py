import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "s70",
    Path(__file__).resolve().parents[2] / "scripts/research/s70_stalled_reader.py",
)
s70 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s70)


def test_stalled_seconds_reads_the_server_line():
    log = "x\nINFO yunshu_gateway: client stopped reading for 6 s on POST /v1/chat/completions; treating it as disconnected\n"
    assert s70.stalled_seconds(log) == 6
    assert s70.stalled_seconds("nothing here") is None


def test_request_body_streams_and_names_the_model():
    import json

    b = json.loads(s70.body("/m/tiny-model/", 64))
    assert b["stream"] is True and b["model"] == "tiny-model" and b["max_tokens"] == 64
