"""Vision attention padded to 96 gives the scores of the unpadded call: the added columns are zero and the scale
stays that of the true head_dim."""

import ast
import importlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from mlx_vlm.models.base import ensure_fused_sdpa

from yunshu_engine.kernels import gpu_probe, vision_head_pad

N = 640


def _qkv(width, dtype):
    mx.random.seed(width)
    return (mx.random.normal((1, 4, N, width)).astype(dtype) for _ in range(3))


def _window_mask(window=64):
    block = mx.arange(N) // window
    return (block[:, None] == block[None, :])[None, None]


def _distance(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return float((mx.linalg.norm(a - b) / mx.linalg.norm(b)).item())


@pytest.mark.parametrize("width", [64, 72, 80, 96, 128])
@pytest.mark.parametrize("masked", [False, True])
def test_padded_scores_are_the_unpadded_ones(width, masked):
    q, k, v = _qkv(width, mx.bfloat16)
    scale = width**-0.5
    mask = _window_mask() if masked else None
    reference = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v.astype(mx.float32),
        scale=scale,
        mask=mask,
    )
    upstream = ensure_fused_sdpa(q, k, v, scale, mask=mask)
    ours = vision_head_pad._padded(ensure_fused_sdpa)(q, k, v, scale, mask=mask)
    assert ours.shape == upstream.shape and ours.dtype == upstream.dtype
    assert _distance(ours, reference) <= _distance(upstream, reference) * 1.05 + 1e-4


def test_a_window_shorter_than_mlx_pads_is_upstreams_call():
    calls = []

    def upstream(q, k, v, scale, mask=None):
        calls.append(q.shape)
        return q

    q = mx.zeros((1, 4, 64, 72), dtype=mx.bfloat16)
    vision_head_pad._padded(upstream)(q, q, q, 1.0)
    assert calls == [q.shape]


def _tower(*modules, under="vision_tower", width=None):
    """A model whose layers are defined in ``modules`` (mlx-vlm module names)."""

    class Vision:
        head_dim = width

    class Config:
        vision_config = Vision()

    class Model:
        config = Config()

        def named_modules(self):
            out = []
            for i, name in enumerate(modules):
                layer = type(f"Layer{i}", (), {"__module__": name})()
                out.append((f"{under}.{i}", layer))
            return out

    return Model()


def _caps(monkeypatch, nax):
    class Caps:
        pass

    Caps.nax = nax
    monkeypatch.setattr(gpu_probe, "caps", lambda: Caps())


def test_install_rebinds_each_form_and_uninstall_puts_them_back(monkeypatch):
    names = [
        "mlx_vlm.models.qwen3_vl.vision",  # ensure_fused_sdpa
        "mlx_vlm.models.qwen2_5_vl.vision",  # mx.fast
        "mlx_vlm.models.granite_vision.vision",  # mx.fast
        "mlx_vlm.models.nemotron_parse.vision",  # base.scaled_dot_product_attention
        "mlx_vlm.models.hunyuan_vl.vision",  # base.chunked_attention
    ]
    modules = [importlib.import_module(n) for n in names]
    before = [dict(vars(m)) for m in modules]
    _caps(monkeypatch, True)
    try:
        assert vision_head_pad.install(_tower(*names)) == sorted(names)
        assert vision_head_pad.install(_tower(*names)) == []
    finally:
        vision_head_pad.uninstall()
    for module, was in zip(modules, before, strict=True):
        assert {k: v for k, v in vars(module).items() if was.get(k) is not v} == {}


@pytest.mark.parametrize("width", [72, 80])
def test_the_mx_a_tower_sees_gives_the_same_scores(width):
    q, k, v = _qkv(width, mx.bfloat16)
    seen = vision_head_pad._Mx()
    assert seen.bfloat16 is mx.bfloat16 and seen.fast.layer_norm is mx.fast.layer_norm
    plain = mx.fast.scaled_dot_product_attention(q, k, v, scale=width**-0.5)
    ours = seen.fast.scaled_dot_product_attention(q, k, v, scale=width**-0.5)
    assert ours.shape == plain.shape and _distance(ours, plain) < 0.02


@pytest.mark.parametrize(
    "under", ["language_model.layers", "audio_tower", "talker.model", "drafter"]
)
def test_only_vision_towers_are_rebound(monkeypatch, under):
    _caps(monkeypatch, True)
    assert (
        vision_head_pad.install(_tower("mlx_vlm.models.qwen3_vl.vision", under=under))
        == []
    )


def test_a_tower_of_another_width_is_left_alone(monkeypatch):
    _caps(monkeypatch, True)
    assert (
        vision_head_pad.install(_tower("mlx_vlm.models.qwen3_vl.vision", width=64))
        == []
    )


def test_nothing_is_rebound_without_nax(monkeypatch):
    _caps(monkeypatch, False)
    assert vision_head_pad.install(_tower("mlx_vlm.models.qwen3_vl.vision")) == []


_COVERED = {
    "mx.fast.scaled_dot_product_attention",
    "scaled_dot_product_attention",  # from ..base
    "ensure_fused_sdpa",
    "chunked_attention",
}
_TOWER_FILE = re.compile(r"vision|visual|vit|image|tower|siglip|dino|encoder")
_MODELS = Path(importlib.util.find_spec("mlx_vlm").origin).parent / "models"


def test_every_tower_calls_attention_in_a_form_the_walk_rebinds():
    """A tower that reaches the fused attention by another name would keep MLX's padding without a word."""
    others = []
    for path in sorted(_MODELS.rglob("*.py")):
        if not _TOWER_FILE.search(path.name) or path.name == "text_encoder.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                name = ast.unparse(node.func)
                if name.endswith(
                    ("scaled_dot_product_attention", "_sdpa", "chunked_attention")
                ):
                    if name not in _COVERED:
                        others.append((str(path.relative_to(_MODELS)), name))
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "mlx"
            ):
                others += [
                    (str(path.relative_to(_MODELS)), a.name)
                    for a in node.names
                    if "dot_product" in a.name
                ]
    assert not others


# Vision towers whose own attention is never MLX's fused one (their softmax is written out): nothing to widen.
_OWN_SOFTMAX = {
    "jina_vlm": "attention written out",
    "kimi_k25": "attention written out",
    "molmo_point": "attention written out",
}


def _wide_tower_families():
    """mlx-vlm families whose vision config has a head of 65 to 95. In a process of its own: importing every family
    registers its kernels in module globals, which the next test would inherit."""
    done = subprocess.run(
        [sys.executable, "-c", _LIST_FAMILIES, str(_MODELS)],
        capture_output=True,
        text=True,
        check=True,
        timeout=240,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


_LIST_FAMILIES = """
import importlib, json, re, sys
from pathlib import Path

found = set()
for folder in sorted(p for p in Path(sys.argv[1]).iterdir() if (p / "config.py").exists()):
    try:
        module = importlib.import_module(f"mlx_vlm.models.{folder.name}.config")
    except ImportError:
        continue
    for name in dir(module):
        if not (name.endswith("Config") and re.search("Vision|Visual", name)):
            continue
        try:
            config = getattr(module, name)()
        except Exception:  # a config with no defaults says nothing here
            continue
        width = getattr(config, "head_dim", None)
        hidden = getattr(config, "hidden_size", None) or getattr(config, "embed_dim", None)
        heads = getattr(config, "num_heads", None) or getattr(config, "num_attention_heads", None)
        if width is None and isinstance(hidden, int) and isinstance(heads, int) and heads:
            width = hidden // heads
        if isinstance(width, int) and 64 < width < 96:
            found.add(folder.name)
print(json.dumps(sorted(found)))
"""


def _sources(family, seen):
    """The family's files and, one import at a time, the sibling modules they take their tower from."""
    if family in seen:
        return ""
    seen.add(family)
    path = _MODELS / Path(*family.split("."))
    files = sorted(path.glob("*.py")) if path.is_dir() else [path.with_suffix(".py")]
    text = "".join(
        f.read_text() for f in files if f.exists() and f.name != "language.py"
    )
    for found in re.findall(r"^from \.\.([\w.]+) import", text, re.M):
        if found not in ("base", "cache", "pooling", "kernels", "rope_utils", "mlp"):
            text += _sources(found, seen)
    return text


def test_every_family_with_a_head_of_65_to_95_reaches_attention_the_walk_rebinds():
    families = _wide_tower_families()
    assert {"qwen4_moe", "qwen3_vl"} & set(families) or "granite_vision" in families
    silent = [
        f
        for f in families
        if f not in _OWN_SOFTMAX
        and not any(call + "(" in _sources(f, set()) for call in _COVERED)
    ]
    assert not silent, silent
