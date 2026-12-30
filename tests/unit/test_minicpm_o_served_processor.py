"""The served engine reads the processor on its own thread, beside the weights and maybe before them."""

import json
import subprocess
import sys

CODE = """
import sys
from pathlib import Path
from yunshu_engine.engine_load import LoadMixin
import mlx_vlm.utils as u
seen = {}
def load_processor(source, **kw):
    seen["registered"] = "mlx_vlm.models.minicpmo5_5" in sys.modules
    return object()
u.load_processor = load_processor
path = Path(sys.argv[1])
import json
LoadMixin._read_processor(path, json.loads((path / "config.json").read_text()), None, False)
print(seen)
"""


def test_the_processor_is_registered_before_it_is_looked_up(tmp_path):
    """12-31: the server had a bare tokenizer for MiniCPM-o 5.5 and refused every recording; loading by hand worked."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "minicpmo5_5"}))
    out = subprocess.run(
        [sys.executable, "-c", CODE, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "{'registered': True}" in out.stdout, out.stderr[-800:]
