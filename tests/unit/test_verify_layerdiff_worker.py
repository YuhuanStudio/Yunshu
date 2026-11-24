"""The refequiv worker runs as a plain script (capture launches it that way): its layerdiff import must not need the package."""

import subprocess
import sys
from pathlib import Path

WORKER = Path(__file__).resolve().parents[2] / "python/yunshu_verify/refequiv/worker.py"


def test_worker_loads_layerdiff_when_run_as_a_script_without_the_package():
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('worker_as_script', {str(WORKER)!r})\n"
        "w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)\n"  # top level, no parent package
        "m = w._load_layerdiff()\n"
        "assert hasattr(m, 'LayerRecorder') and hasattr(m, 'capture')\n"
        "print('ok')\n"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd="/"
    )
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-500:]


def test_the_recorder_wraps_the_layer_classes_of_the_loaded_model_whatever_they_are_called():
    import pytest

    nn = pytest.importorskip("mlx.nn")
    from yunshu_verify import layerdiff

    class TransformerBlock(nn.Module):  # mlx-lm's Qwen2 layer: not named *DecoderLayer
        def __call__(self, x):
            return x

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [TransformerBlock(), TransformerBlock()]

    class Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

    class Engine:
        def __init__(self):
            self.lm = Outer()

    root = Engine()
    assert layerdiff.layer_classes(root) == {TransformerBlock}
    rec = layerdiff.LayerRecorder(object())
    assert rec.install(root) == 1
    assert rec.install(root) == 0  # already wrapped: never twice
