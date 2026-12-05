"""CPU checks for the speculation tuner: the user's prompts, the table and the winner, the speed measurement against a fake server."""

import json

import pytest

from yunshu_engine import spec_tune


def test_user_prompts_are_read_one_per_line_in_text_or_json():
    got = spec_tune.parse_prompts(
        'first prompt\n\n{"prompt": "second"}\n"third quoted"\n'
    )
    assert got == {
        "yours-1": "first prompt",
        "yours-2": "second",
        "yours-3": "third quoted",
    }


def test_the_built_in_kinds_come_first_and_a_variant_differs_per_row_and_repetition():
    work = spec_tune.workloads({"yours-1": "mine"})
    assert list(work) == ["prose", "code", "math", "yours-1"]
    assert (
        len({spec_tune.variant("x", r, p) for r in range(3) for p in range(3)}) == 9
    )  # no prefix cache hit on a measured request


def test_the_table_compares_every_mode_with_spec_off_and_the_best_mean_wins():
    results = {
        "off": {"prose x1 @256": 100.0, "math x1": 100.0},
        "mtp": {"prose x1 @256": 130.0, "math x1": 150.0},
        "dflash": {"prose x1 @256": 90.0, "math x1": 200.0},
    }
    rows = {r["mode"]: r for r in spec_tune.table(results)}
    assert rows["off"]["geomean"] == pytest.approx(1.0) and rows["mtp"]["ratio"][
        "math x1"
    ] == pytest.approx(1.5)
    assert rows["dflash"]["worst"] == pytest.approx(
        0.9
    )  # the table shows where a mode loses
    assert (
        spec_tune.pick_winner(list(rows.values()))
        == "mtp"  # sqrt(1.3 * 1.5) beats sqrt(0.9 * 2.0)
    )  # 0.9 * 2.0 beats 1.3 * 1.5 in the geometric mean? sqrt(1.8) < sqrt(1.95)
    only_loss = {"off": {"a": 100.0}, "mtp": {"a": 80.0}}
    assert spec_tune.pick_winner(spec_tune.table(only_loss)) == "off"
    with pytest.raises(ValueError):
        spec_tune.table({"mtp": {"a": 1.0}})


class _Resp:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        return None

    def iter_lines(self):
        return iter(self.lines)


class _Client:
    """A fake OpenAI-style server: every stream is 10 tokens, 0.1 s apart on the fake clock."""

    def __init__(self, ticks):
        self.ticks = ticks

    def stream(self, method, url, json=None):
        assert url == "/v1/chat/completions" and json["stream"]
        events = ['data: {"choices": [{"delta": {"content": "t"}}]}' for _ in range(10)]
        events.append('data: {"choices": [], "usage": {"completion_tokens": 10}}')
        events.append("data: [DONE]")
        return _Resp(events)


def test_decode_speed_is_tokens_after_the_first_over_the_first_to_last_time():
    t = iter(float(i) * 0.1 for i in range(100))
    tps, tokens = spec_tune.stream_decode_tps(
        _Client(None), {"stream": True}, clock=lambda: next(t)
    )
    assert tokens == 10 and tps == pytest.approx(
        9 / 0.9
    )  # first token at 0.0 s, last at 0.9 s


def test_measure_server_returns_a_median_per_workload_and_row_count(monkeypatch):
    seen = []
    monkeypatch.setattr(
        spec_tune,
        "stream_decode_tps",
        lambda client, body: (seen.append(body) or 50.0, 10),
    )
    got = spec_tune.measure_server(
        object(), "m", {"prose": "p"}, rows=(1, 2), lengths=(8,), reps=1
    )
    assert got == {"prose x1 @8": 50.0, "prose x2 @8": 50.0}
    assert (
        len(seen) == (1 + 2) * 2
    )  # a warm-up repetition and one measured, for 1 and 2 rows
    assert all(b["temperature"] == 0 and b["max_tokens"] == 8 for b in seen)


def test_the_measuring_server_listens_on_loopback_only():
    """`yunshu serve` refuses 0.0.0.0 without authentication: the tuner's servers are this Mac's alone (the first real run died on it)."""
    from pathlib import Path

    from yunshu_cli.tune import serve_command

    cmd = serve_command(Path("/m"), 18997)
    assert (
        cmd[cmd.index("--host") + 1] == "127.0.0.1"
        and cmd[cmd.index("--port") + 1] == "18997"
        and "--no-console" in cmd
    )


def test_the_modes_follow_the_engines_own_capability_checks(tmp_path, monkeypatch):
    """MTP is offered when the engine says the checkpoint has a loadable head (Qwen4's head is not Qwen3.5's layout: the first real run
    found a model whose head the tuner's own detector missed); a DFlash2 drafter when the engine finds one."""
    import json

    from yunshu_engine import mtp_checkpoint, spec_select
    from yunshu_engine.arch import registry

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    monkeypatch.setattr(registry, "is_spec_model_type", lambda t: t == "qwen4_moe")
    monkeypatch.setattr(mtp_checkpoint, "is_mtp_capable", lambda path: True)
    monkeypatch.setattr(
        spec_select, "find_dflash_drafter", lambda cfg, models_dir, path: "/d/Dflash2"
    )
    names = [m.name for m in spec_tune.available_modes(tmp_path)]
    assert names == ["off", "mtp", "dflash", "dmtp"]
    monkeypatch.setattr(registry, "is_spec_model_type", lambda t: False)
    assert [m.name for m in spec_tune.available_modes(tmp_path)] == [
        "off"
    ]  # a family with no speculative path


def _model_dir(path, **config):
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config))
    (path / "model.safetensors").write_bytes(b"x")
    return path


def test_other_quantizations_are_found_by_architecture_and_sizes_not_by_name(tmp_path):
    """Same architecture, layers, sizes and vocabulary, a different quantization: a target variant. A different size, a drafter and the target
    itself are not."""
    cfg = {
        "model_type": "m",
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "vocab_size": 100,
    }
    target = _model_dir(tmp_path / "org" / "A-oQ4e", **cfg, quantization={"bits": 4})
    same = _model_dir(tmp_path / "org" / "A-8bit", **cfg, quantization={"bits": 8})
    _model_dir(tmp_path / "org" / "other-size", **{**cfg, "hidden_size": 128})
    _model_dir(tmp_path / "org" / "A-Dflash", **cfg, dflash_config={"block_size": 8})
    assert spec_tune.target_variants(target, tmp_path) == [same]


def test_the_quality_note_reads_a_cached_number_and_says_so_when_there_is_none(
    tmp_path,
):
    assert "no quality number" in spec_tune.quality_note(tmp_path)
    (tmp_path / "quality.json").write_text(json.dumps({"kld": 0.012}))
    assert spec_tune.quality_note(tmp_path) == "kld 0.012"


def test_every_matching_drafter_is_offered_at_every_drafter_precision(
    tmp_path, monkeypatch
):
    from yunshu_engine import spec_select

    target = _model_dir(tmp_path / "T", model_type="m")
    monkeypatch.setattr(
        spec_select,
        "find_dflash_drafters",
        lambda cfg, models_dir, path: ["/d/Dflash2", "/d/Dflash2-W4A16"],
    )
    got = spec_tune.drafter_variants(target)
    assert len(got) == 6 and {dict(m.env)["YUNSHU_DRAFT_BITS"] for m in got} == {
        "0",
        "8",
        "4",
    }
    assert {m.setting for m in got} == {"/d/Dflash2", "/d/Dflash2-W4A16"}
