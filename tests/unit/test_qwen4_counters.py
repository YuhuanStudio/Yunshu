import importlib.util
from pathlib import Path


def _load():
    spec = importlib.util.spec_from_file_location(
        "qwen4_counters",
        Path(__file__).parents[2] / "scripts" / "research" / "qwen4_counters.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_idle_lines_are_read_from_the_driver_log():
    log = (
        "2026-12-04 INFO yunshu_engine.round_driver.driver: round driver idle: 120 decode steps (3 pipelined), 14.2 ms in a step, "
        "1.5 ms between steps; not pipelined by blocker: {'head': 117}; lane one-row plan hits: 0\n"
        "other line\n"
        "round driver idle: 10 decode steps (10 pipelined), 9.0 ms in a step, 0.2 ms between steps; not pipelined by blocker: none; lane one-row plan hits: 4400\n"
    )
    rows = _load().idle_lines(log)
    assert (
        rows[0]["decode_steps"] == 120
        and rows[0]["pipelined"] == 3
        and rows[0]["blockers"] == "{'head': 117}"
    )
    assert rows[1]["blockers"] == "none" and rows[1]["lane_one_row_plan_hits"] == 4400


def test_get_json_tries_the_mounted_prefixes():
    class R:
        def __init__(self, code):
            self.status_code = code

        def json(self):
            return {"ok": 1}

    class Http:
        def get(self, path):
            return R(200 if path == "/v1/yunshu/kernel-fallbacks" else 404)

    got = _load().get_json(Http(), "/kernel-fallbacks")
    assert got == {"path": "/v1/yunshu/kernel-fallbacks", "data": {"ok": 1}}
