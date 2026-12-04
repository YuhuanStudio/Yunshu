"""The comparison must fail if isolated HOME hides the requested drafter."""

import importlib.util

import pytest

from tests.support.harness_path import harness_path

_spec = importlib.util.spec_from_file_location("tfbench", harness_path("tfbench.py"))
tfbench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tfbench)


def test_yunshu_passes_drafter_explicitly():
    original = {}
    mode, env = tfbench.spec_request("yunshu", original)
    assert mode == "dflash"
    assert env["YUNSHU_DRAFT"] == tfbench.D
    assert original == {}


@pytest.mark.parametrize(
    "override,mode", [("mtp", "mtp"), ("off", "off"), ("/draft", "dflash")]
)
def test_explicit_ab_arm_is_preserved(override, mode):
    actual, env = tfbench.spec_request("yunshu", {"YUNSHU_DRAFT": override})
    assert actual == mode
    assert env["YUNSHU_DRAFT"] == override


@pytest.mark.parametrize(
    "log",
    [
        "",
        "Speculative decoding: dflash (automatic)",
        "Speculative decoding: dflash (automatic)\nBatch runner: apc=off draft=mtp block=6",
    ],
)
def test_dflash_fails_closed_on_missing_or_fallback_runner(tmp_path, log):
    server = object.__new__(tfbench.Srv)
    server.engine = "yunshu"
    server.requested_spec_mode = "dflash"
    server.log = tmp_path / "server.log"
    server.log.write_text(log)
    with pytest.raises(RuntimeError, match="requested spec=dflash"):
        server.verify_spec_mode()


def test_records_actual_runner_mode(tmp_path):
    server = object.__new__(tfbench.Srv)
    server.engine = "yunshu"
    server.requested_spec_mode = "dflash"
    server.log = tmp_path / "server.log"
    server.log.write_text("Batch runner: apc=32.0GiB draft=dflash block=8")
    server.verify_spec_mode()
    assert server.engaged_spec_mode == "dflash"


@pytest.mark.parametrize("actual", ["dflash", "mtp", None])
def test_server_launch_checks_fresh_log_and_cleans_up(monkeypatch, tmp_path, actual):
    import io

    monkeypatch.setattr(tfbench, "OUT", tmp_path)
    # the target and the drafter configs live on the benchmark machine: same hidden size
    monkeypatch.setattr(tfbench, "_hidden_size", lambda _p: 5120)
    monkeypatch.setattr(tfbench, "free_port", lambda: 18999)
    monkeypatch.setattr(tfbench, "owns_listener", lambda *args: True)
    # the default target fits the 27B drafter (same hidden size); pin it so the test needs no model on disk
    monkeypatch.setattr(tfbench, "_hidden_size", lambda _path: 5120)
    log = tmp_path / "out/server-repeat.log"
    log.parent.mkdir()
    log.write_text("Batch runner: apc=off draft=dflash block=8\n")
    launched = {}

    class Proc:
        pid = 123456789

        def poll(self):
            return None

    def launch(cmd, **kw):
        launched.update(cmd=cmd, env=kw["env"])
        if actual:
            kw["stdout"].write(
                f"Batch runner: apc=off draft={actual} block=8\n".encode()
            )
            kw["stdout"].flush()
        kw["stdout"].close()
        return Proc()

    monkeypatch.setattr(tfbench.subprocess, "Popen", launch)
    monkeypatch.setattr(
        tfbench.urllib.request,
        "urlopen",
        lambda *_a, **_kw: io.BytesIO(b'{"data":[{"id":"test"}]}'),
    )
    killed = []
    monkeypatch.setattr(tfbench.Srv, "kill", lambda s: killed.append(s.proc))
    if actual == "dflash":
        server = tfbench.Srv("yunshu", {}, "repeat")
        assert server.engaged_spec_mode == "dflash"
        assert not killed
    else:
        with pytest.raises(RuntimeError, match="requested spec=dflash"):
            tfbench.Srv("yunshu", {}, "repeat")
        assert len(killed) == 1
    assert launched["env"]["YUNSHU_CONSOLE"] == "0"
    assert launched["env"]["YUNSHU_DRAFT"] == tfbench.D
    assert launched["env"]["HOME"] == str(tmp_path / "home/repeat")


@pytest.mark.parametrize(
    "tag_args,tag",
    [
        (["--tag", "-dflash"], "-dflash"),
        (["--tag=-dflash"], "-dflash"),
        (["--tag", "plain"], "plain"),
        (["--tag", ""], ""),
    ],
)
def test_queued_tag_suffix_is_a_value(tag_args, tag):
    argv = [
        "--engine",
        "yunshu",
        "--part",
        "decode",
        "--out",
        "result.jsonl",
        *tag_args,
        "--env",
        f"YUNSHU_DRAFT={tfbench.D}",
    ]
    original = list(argv)
    args = tfbench.parse_args(argv)
    assert args.tag == tag
    assert args.env == [f"YUNSHU_DRAFT={tfbench.D}"]
    assert argv == original


def test_tag_does_not_consume_next_registered_option():
    with pytest.raises(SystemExit) as exc:
        tfbench.parse_args(
            [
                "--engine",
                "yunshu",
                "--part",
                "decode",
                "--out",
                "x",
                "--tag",
                "--env",
                f"YUNSHU_DRAFT={tfbench.D}",
            ]
        )
    assert exc.value.code == 2


def test_cpu_preflight_checks_legacy_tag_without_starting_server(
    monkeypatch, tmp_path, capsys
):
    import sys

    (tmp_path / "config.json").write_text(
        '{"model_type":"qwen3_5","mtp_num_hidden_layers":1}'
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map":{"mtp.fc.weight":"m.safetensors"}}'
    )
    # the tmp target has no hidden size; the drafter config on the benchmark machine has one, so the
    # result must not depend on whether the drafter is on this disk (it is on the M5, not on the M3)
    monkeypatch.setattr(
        tfbench, "_hidden_size", lambda p: None if str(p) == str(tmp_path) else 5120
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tfbench",
            "--engine",
            "yunshu",
            "--part",
            "decode",
            "--out",
            str(tmp_path / "result.jsonl"),
            "--tag",
            "-dflash",
            "--model",
            str(tmp_path),
            "--dry-run",
        ],
    )
    prompts = []
    monkeypatch.setattr(
        tfbench, "load_prompt", lambda name: prompts.append(name) or "prompt"
    )
    monkeypatch.setattr(
        tfbench, "Srv", lambda *_a, **_k: pytest.fail("CPU preflight launched a server")
    )
    tfbench.main()
    assert len(prompts) == 6
    # The legacy "-dflash" tag no longer selects the mode: the drafter follows the target (a94e6a593).
    # A tmp target without a hidden size is not the 27B, so it drafts with its MTP head.
    out = capsys.readouterr().out
    assert '"requested_spec_mode": "mtp"' in out
    assert '"YUNSHU_DRAFT": "mtp"' in out
    assert not (tmp_path / "result.jsonl").exists()


def test_fatal_startup_does_not_spend_queue_time_polling(monkeypatch, tmp_path):
    monkeypatch.setattr(tfbench, "OUT", tmp_path)
    monkeypatch.setattr(tfbench, "free_port", lambda: 18999)
    monkeypatch.setattr(tfbench, "owns_listener", lambda *args: True)
    # D16: 18999 is in the band other tests, agents and the console listen on; when something holds it Srv asks lsof (subprocess.run -> the Popen patched below, stdout an int) before it launches
    monkeypatch.setattr(tfbench, "assert_port_free", lambda *a, **k: None)

    class Proc:
        def poll(self):
            return None

    def launch(_cmd, **kw):
        kw["stdout"].write(b"FATAL: model load failed: hidden-size mismatch\n")
        kw["stdout"].flush()
        return Proc()

    monkeypatch.setattr(tfbench.subprocess, "Popen", launch)
    monkeypatch.setattr(
        tfbench.urllib.request,
        "urlopen",
        lambda *_a, **_kw: pytest.fail("polled fatal server"),
    )
    killed = []
    monkeypatch.setattr(tfbench.Srv, "kill", lambda s: killed.append(s.proc))
    with pytest.raises(RuntimeError, match="startup failed"):
        tfbench.Srv("yunshu", {}, "fatal")
    assert len(killed) == 1


def test_kill_drops_the_servers_prefix_cache_keeps_logs(tmp_path):
    srv = tfbench.Srv.__new__(tfbench.Srv)
    srv.home = tmp_path / "home" / "t"
    apc = srv.home / ".yunshu" / "cache" / "apc" / "x"
    apc.mkdir(parents=True)
    (apc / "exact.safetensors").write_bytes(b"0" * 1024)
    (srv.home / "server.log").write_text("log")

    class Done:
        pid = 0

        def poll(self):
            return 0

    srv.proc = Done()
    srv.kill()
    assert not (srv.home / ".yunshu" / "cache").exists()
    assert (srv.home / "server.log").read_text() == "log"


def test_busy_port_pool_waits_and_recovers(monkeypatch):
    calls = []
    now = [0.0]

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def setsockopt(self, *args):
            pass

        def bind(self, address):
            calls.append(address[1])
            if now[0] < 3:
                raise OSError("busy")

    monkeypatch.setenv("TFB_PORT_LAST", "18990")
    monkeypatch.setattr(tfbench.socket, "socket", Socket)

    def sleep(seconds):
        now[0] += seconds

    assert (
        tfbench.free_port(wait_s=5, interval_s=3, sleep=sleep, clock=lambda: now[0])
        == 18990
    )
    assert calls == [18990, 18990]
    now[0] = 0
    with pytest.raises(RuntimeError, match="bounded wait"):
        tfbench.free_port(wait_s=2, interval_s=3, sleep=sleep, clock=lambda: now[0])
    assert now[0] == 2


def test_optional_client_timestamps_are_exact_and_not_in_default_schema(monkeypatch):
    import json

    payloads = [
        dict(choices=[dict(delta=dict(content="hello"), finish_reason="stop")]),
        dict(usage=dict(completion_tokens=1, prompt_tokens=10)),
        "[DONE]",
    ]

    class Response:
        def __enter__(self):
            return iter(
                b"data: "
                + (p.encode() if isinstance(p, str) else json.dumps(p).encode())
                + b"\n"
                for p in payloads
            )

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(
        tfbench.urllib.request, "urlopen", lambda *args, **kw: Response()
    )
    for capture in (False, True):
        times = iter((1.0, 1.1, 1.2))
        monkeypatch.setattr(tfbench.time, "perf_counter", lambda: next(times))
        result = tfbench.send("http://fake", {}, capture_timestamps=capture)
        assert result["ttft_s"] == 0.1
        if capture:
            assert result["_sent_at_s"] == 1.0
            assert result["_first_at_s"] == 1.1
        else:
            assert "_sent_at_s" not in result and "_first_at_s" not in result


def test_ready_request_carries_the_configured_key():
    request = tfbench.ready_request("http://x", {"YUNSHU_AUTH_TOKEN": "tok"})
    assert request.get_header("Authorization") == "Bearer tok"
    assert tfbench.ready_request("http://x", {}).get_header("Authorization") == (
        "Bearer k"
    )


def test_send_surfaces_energy_from_x_yunshu(monkeypatch):
    import json as _json

    energy = {"decode": {"joules_per_token": 0.05, "gpu_watts_mean": 11.0}}
    chunks = [
        {"choices": [{"delta": {"content": "a"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"usage": {"completion_tokens": 2, "prompt_tokens": 1}},
        {"x_yunshu": {"energy": energy}},
    ]
    lines = [b"data: " + _json.dumps(c).encode() + b"\n" for c in chunks]
    lines.append(b"data: [DONE]\n")

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def __iter__(self):
            return iter(lines)

    monkeypatch.setattr(tfbench.urllib.request, "urlopen", lambda *a, **k: Resp())
    out = tfbench.send("http://x", {"messages": []})
    assert out["energy"] == energy
    assert out["joules_per_token"] == 0.05
    assert out["xy"]["energy"] == energy


def test_benchmark_console_defaults_off_without_mutating_the_arm():
    arm = {"YUNSHU_DRAFT": "off"}
    _, env = tfbench.spec_request("yunshu", arm)
    assert env["YUNSHU_CONSOLE"] == "0"
    assert "YUNSHU_CONSOLE" not in arm
    _, explicit = tfbench.spec_request("yunshu", {"YUNSHU_CONSOLE": "1"})
    assert explicit["YUNSHU_CONSOLE"] == "1"
