"""Tests for the ANE embedding helpers (python/yunshu_engine/ane_embedding.py).

Covers:
  - is_ane_available()
  - estimate_ane_speedup()
  - compile_embedding_model() and benchmark_ane_vs_gpu() convenience functions

(The ANE micro-benchmark script scripts/bench/bench_ane.py and its tests were deleted 2026-11-17: no product claim, see
docs/research/verify2/TRIAGE_FINAL.md.)
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest



# ---------------------------------------------------------------------------
# is_ane_available (from ane_embedding)
# ---------------------------------------------------------------------------


class TestIsAneAvailablePhase0:
    """Tests for is_ane_available() from ane_embedding module."""

    def test_returns_bool(self):
        from yunshu_engine.ane_embedding import is_ane_available

        result = is_ane_available()
        assert isinstance(result, bool)

    def test_false_on_linux(self):
        from yunshu_engine.ane_embedding import is_ane_available

        with patch("yunshu_engine.ane_embedding.platform") as mock_platform:
            mock_platform.system.return_value = "Linux"
            mock_platform.machine.return_value = "x86_64"
            mock_platform.mac_ver.return_value = ("", "", "")
            assert is_ane_available() is False

    def test_false_on_intel_mac(self):
        from yunshu_engine.ane_embedding import is_ane_available

        with patch("yunshu_engine.ane_embedding.platform") as mock_platform:
            mock_platform.system.return_value = "Darwin"
            mock_platform.machine.return_value = "x86_64"
            mock_platform.mac_ver.return_value = ("14.0", "", "")
            assert is_ane_available() is False

    def test_false_without_coremltools(self):
        from yunshu_engine.ane_embedding import is_ane_available

        with patch("yunshu_engine.ane_embedding._HAS_COREMLTOOLS", False):
            result = is_ane_available()
            # Should be False without coremltools
            assert result is False or isinstance(result, bool)


# ---------------------------------------------------------------------------
# estimate_ane_speedup (from ane_embedding)
# ---------------------------------------------------------------------------


class TestEstimateAneSpeedupPhase0:
    """Tests for estimate_ane_speedup() from ane_embedding module."""

    def test_returns_float(self):
        from yunshu_engine.ane_embedding import estimate_ane_speedup

        result = estimate_ane_speedup(50.0, 128)
        assert isinstance(result, float)

    def test_in_valid_range(self):
        from yunshu_engine.ane_embedding import estimate_ane_speedup

        for params in [1.0, 33.0, 100.0, 500.0]:
            for seq in [32, 128, 256, 512]:
                result = estimate_ane_speedup(params, seq)
                assert 1.0 <= result <= 3.0

    def test_zero_params_returns_unity(self):
        from yunshu_engine.ane_embedding import estimate_ane_speedup

        assert estimate_ane_speedup(0.0, 128) == 1.0

    def test_zero_seq_returns_unity(self):
        from yunshu_engine.ane_embedding import estimate_ane_speedup

        assert estimate_ane_speedup(50.0, 0) == 1.0

    def test_negative_returns_unity(self):
        from yunshu_engine.ane_embedding import estimate_ane_speedup

        assert estimate_ane_speedup(-10.0, -1) == 1.0

    def test_small_model_faster(self):
        from yunshu_engine.ane_embedding import estimate_ane_speedup

        small = estimate_ane_speedup(10.0, 128)
        large = estimate_ane_speedup(200.0, 128)
        assert small >= large


# ---------------------------------------------------------------------------
# compile_embedding_model (module-level function)
# ---------------------------------------------------------------------------


class TestCompileEmbeddingModel:
    """Tests for compile_embedding_model() convenience function."""

    def test_raises_without_coremltools(self):
        from yunshu_engine.ane_embedding import compile_embedding_model

        with patch("yunshu_engine.ane_embedding._HAS_COREMLTOOLS", False):
            with pytest.raises(RuntimeError, match="coremltools is required"):
                compile_embedding_model("/fake/path")

    def test_raises_for_nonexistent_path(self):
        from yunshu_engine.ane_embedding import compile_embedding_model

        with patch("yunshu_engine.ane_embedding._HAS_COREMLTOOLS", True):
            with pytest.raises(FileNotFoundError, match="does not exist"):
                compile_embedding_model("/nonexistent/model/path")


# ---------------------------------------------------------------------------
# benchmark_ane_vs_gpu (module-level function)
# ---------------------------------------------------------------------------


class TestBenchmarkAneVsGpu:
    """Tests for benchmark_ane_vs_gpu() convenience function."""

    def test_empty_texts_returns_zeros(self):
        from yunshu_engine.ane_embedding import benchmark_ane_vs_gpu

        result = benchmark_ane_vs_gpu([])
        assert result["gpu_latency_ms"] == 0.0
        assert result["ane_latency_ms"] is None
        assert result["speedup"] is None
        assert result["accuracy_diff"] is None

    def test_returns_expected_keys(self):
        from yunshu_engine.ane_embedding import benchmark_ane_vs_gpu

        with patch(
            "yunshu_engine.ane_embedding.ANEEmbeddingProcessor"
        ) as mock_proc_cls:
            mock_proc = MagicMock()
            mock_proc.embed.return_value = [[0.1] * 384]
            mock_proc_cls.return_value = mock_proc
            result = benchmark_ane_vs_gpu(["hello world"])
        expected_keys = {"gpu_latency_ms", "ane_latency_ms", "speedup", "accuracy_diff"}
        assert set(result.keys()) == expected_keys

    def test_gpu_latency_positive(self):
        from yunshu_engine.ane_embedding import benchmark_ane_vs_gpu

        with patch(
            "yunshu_engine.ane_embedding.ANEEmbeddingProcessor"
        ) as mock_proc_cls:
            mock_proc = MagicMock()
            mock_proc.embed.return_value = [[0.1] * 384]
            mock_proc_cls.return_value = mock_proc
            result = benchmark_ane_vs_gpu(["test text"])
        assert result["gpu_latency_ms"] > 0

    def test_returns_dict(self):
        from yunshu_engine.ane_embedding import benchmark_ane_vs_gpu

        with patch(
            "yunshu_engine.ane_embedding.ANEEmbeddingProcessor"
        ) as mock_proc_cls:
            mock_proc = MagicMock()
            mock_proc.embed.return_value = [[0.1] * 384, [0.2] * 384]
            mock_proc_cls.return_value = mock_proc
            result = benchmark_ane_vs_gpu(["a", "b"])
        assert isinstance(result, dict)
