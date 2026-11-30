"""Tests for MLX executor — GPU thread safety."""


class TestMLXExecutor:
    """Test the MLX executor singleton."""

    def test_get_executor_returns_same_instance(self):
        from yunshu_engine.mlx_executor import get_mlx_executor

        e1 = get_mlx_executor()
        e2 = get_mlx_executor()
        assert e1 is e2

    def test_executor_is_threadpool(self):
        from concurrent.futures import ThreadPoolExecutor

        from yunshu_engine.mlx_executor import get_mlx_executor

        e = get_mlx_executor()
        assert isinstance(e, ThreadPoolExecutor)

    def test_executor_max_workers_is_one(self):
        from yunshu_engine.mlx_executor import get_mlx_executor

        e = get_mlx_executor()
        assert e._max_workers == 1

    def test_generation_stream_is_the_executors_own_and_needs_no_text_library(self):
        """Yunshu's stream is created by Yunshu (not taken from the text library's generate module): work in it on the executor
        thread finishes (.item() finds the stream), and synchronizing from another thread does not raise."""
        import mlx.core as mx

        from yunshu_engine import mlx_executor as ex

        def work() -> int:
            with mx.stream(ex.generation_stream()):
                return int((mx.ones((4,)) + 1).sum().item())

        assert ex.get_mlx_executor().submit(work).result(timeout=60) == 8
        assert ex.generation_stream() is ex.generation_stream()
        ex.synchronize_streams()  # from the test thread: a thread-local stream of another thread is skipped, not fatal
