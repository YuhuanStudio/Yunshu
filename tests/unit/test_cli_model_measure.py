"""`yunshu model benchmark` measures the running server (the served path), not a stock mlx_lm loop."""

import inspect

from yunshu_cli import chat_stream, model


def test_measure_turn_reads_ttft_decode_speed_and_cache_counts(monkeypatch):
    def fake_stream(url, payload, turn):
        assert (
            payload["model"] == "m"
            and payload["temperature"] == 0
            and url == "http://x"
        )
        turn.t_start, turn.t_first, turn.t_end = 10.0, 10.5, 12.5
        turn.usage = {
            "prompt_tokens": 40,
            "completion_tokens": 21,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
        yield "content", "a"

    monkeypatch.setattr(chat_stream, "stream_turn", fake_stream)
    got = model.measure_turn("http://x", "m", "hi", 21)
    assert (
        got["ttft_s"] == 0.5
        and got["prompt_tokens"] == 40
        and got["cached_tokens"] == 0
    )
    assert got["decode_tok_s"] == 20 / 2.0


def test_benchmark_command_has_no_stock_generation_loop():
    src = inspect.getsource(model.benchmark_model) + inspect.getsource(
        model.measure_turn
    )
    assert (
        "generate_step" not in src and "mlx_lm" not in src and "import mlx" not in src
    )
