"""The KLD reference arm's GatedDeltaNet is an independent exact fp32 recurrence (PM-KLDREF-INHERIT); numpy stands in for mlx (CPU)."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from kldcap import exactgdn, stage  # noqa: E402
from kldcap.metrics import Window  # noqa: E402

XP = types.SimpleNamespace(
    float32=np.float32,
    zeros=np.zeros,
    zeros_like=np.zeros_like,
    exp=np.exp,
    logaddexp=np.logaddexp,
    repeat=np.repeat,
    stack=np.stack,
    where=np.where,
)


def brute(q, k, v, g, beta):
    """float64, per head, written from the delta-rule definition (S <- g S; S <- S + beta k (v - S k)^T ...)."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    q, k = (
        np.repeat(q, Hv // Hk, -2).astype(np.float64),
        np.repeat(k, Hv // Hk, -2).astype(np.float64),
    )
    out = np.zeros((B, T, Hv, Dv))
    for b in range(B):
        for h in range(Hv):
            S = np.zeros((Dv, Dk))
            for t in range(T):
                S = S * float(g[b, t, h])
                pred = S @ k[b, t, h]
                S = S + float(beta[b, t, h]) * np.outer(v[b, t, h] - pred, k[b, t, h])
                out[b, t, h] = S @ q[b, t, h]
    return out, S


def inputs(T=9, seed=0):
    r = np.random.default_rng(seed)
    q = r.normal(size=(1, T, 2, 8)).astype(np.float32)
    k = r.normal(size=(1, T, 2, 8)).astype(np.float32)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = r.normal(size=(1, T, 4, 6)).astype(np.float32)
    g = r.uniform(0.7, 0.99, size=(1, T, 4)).astype(np.float32)
    beta = r.uniform(0.1, 0.9, size=(1, T, 4)).astype(np.float32)
    return q, k, v, g, beta


def test_recurrence_matches_the_definition():
    q, k, v, g, beta = inputs()
    y, s = exactgdn.exact_recurrence(XP, q, k, v, g, beta)
    want, _ = brute(q, k, v, g, beta)
    assert np.allclose(y, want, atol=1e-5)
    assert y.dtype == np.float32 and s.dtype == np.float32


def test_g_beta_are_computed_in_fp32_from_the_raw_gate_inputs():
    r = np.random.default_rng(1)
    a = r.normal(size=(1, 5, 4)).astype(
        np.float16
    )  # a half-precision gate input must not round g
    b = r.normal(size=(1, 5, 4)).astype(np.float16)
    A_log, dt = r.normal(size=4).astype(np.float16), r.normal(size=4).astype(np.float16)
    g, beta = exactgdn.exact_g_beta(XP, a, b, A_log, dt)
    x = a.astype(np.float64) + dt.astype(np.float64)
    want = np.exp(-np.exp(A_log.astype(np.float64)) * np.logaddexp(x, 0))
    assert g.dtype == np.float32 and np.allclose(g, want, atol=1e-6)
    assert np.allclose(beta, 1 / (1 + np.exp(-b.astype(np.float64))), atol=1e-6)


def test_install_routes_every_entry_point_and_counts():
    calls = [0]
    seen = []

    def fake(*a, **k):
        raise AssertionError("served-tree kernel ran")

    mod = types.SimpleNamespace(
        gated_delta_update=object(),
        gated_delta_kernel=fake,
        gated_delta_chunked=fake,
        gated_delta_ops=fake,
        _compute_g_beta=fake,
    )
    fast = types.SimpleNamespace(gated_delta_update=fake)
    assert exactgdn.install(XP, [mod], fast, seen.append, calls) == 1
    q, k, v, g, beta = inputs(T=130)
    for fn in (
        mod.gated_delta_kernel,
        mod.gated_delta_chunked,
        mod.gated_delta_ops,
        fast.gated_delta_update,
    ):
        fn(q, k, v, g, beta, None, None)
    assert calls[0] == 4 and len(seen) == 4 * 2  # synced every 64 tokens
    assert (
        exactgdn.install(XP, [types.SimpleNamespace()], None, None, calls) == 0
    )  # nothing to patch: the caller fails closed


def win(gdn):
    w = Window(
        np.zeros((1, 1), np.int32),
        np.zeros((1, 1), np.float32),
        np.zeros(1, np.float32),
        np.zeros(1, np.int32),
        3,
    )
    if gdn is not None:
        w.gdn_calls = gdn
    return w


def test_reference_without_exact_gdn_fails_closed():
    assert (
        stage.ref_engagement({"a": win(None)}) == 3
    )  # non-hybrid family: no GDN record
    assert stage.ref_engagement({"a": win(5)}) == 3
    with pytest.raises(RuntimeError, match="exact GatedDeltaNet"):
        stage.ref_engagement({"a": win(0)})


def test_reference_cache_key_changed_with_the_algorithm():
    import inspect

    from yunshu_verify import abkld

    assert "ref-fp32-attention-v3" not in inspect.getsource(abkld)


def test_exact_gdn_loads_when_capture_runs_as_a_script():
    """The reference server runs capture.py as a script, not as kldcap.capture: a relative import broke the first pilot (rc=1)."""
    import subprocess

    code = (
        "import importlib.util, sys; p = sys.argv[1]; "
        "spec = importlib.util.spec_from_file_location('capture_as_script', p); m = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(m); assert m.load_exactgdn().exact_recurrence"
    )
    path = Path(__file__).resolve().parents[2] / "scripts" / "kldcap" / "capture.py"
    r = subprocess.run(
        [sys.executable, "-I", "-c", code, str(path)], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr[-400:]
