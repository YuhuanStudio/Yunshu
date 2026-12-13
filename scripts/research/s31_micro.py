"""SPEC-31: single-op device checks of the Qwen3 attention pieces (random fp16 inputs, numpy fp32 reference), one process per test.

  s31_micro.py TEST --cache DIR --out FILE      TEST: scores | scores_outlier | rope | ctx | ctx_outlier
Shapes are the Qwen3-0.6B ones (16 heads, head_dim 128, 128 tokens). The device result is compared with the fp32 numpy value of the same
op on the same fp16 inputs, so what is measured is the device op, not the model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_engine.ane.native import NativeSession  # noqa: E402
from yunshu_engine.ane.native.mil import Blob, surface_type  # noqa: E402
from yunshu_engine.ane.qwen3_program import rotate_half_matrix  # noqa: E402

NH, HD, T = 16, 128, 128
QC = NH * HD


def set_shape(nh: int, hd: int, t: int) -> None:
    global NH, HD, T, QC
    NH, HD, T, QC = nh, hd, t, nh * hd


def program(test: str):
    """(mil, blob, input shapes, output shape)."""
    blob = Blob()
    L: list[str] = []

    def emit(name, shape, expr):
        L.append(
            f"        tensor<fp16, [{', '.join(map(str, shape))}]> {name} = {expr};"
        )
        return name

    st_in, _ = surface_type(QC, T)
    if test.startswith("scores"):
        # q, k flat [QC, T] -> heads -> scores = q^T k per head -> [NH*T, T]
        emit("qt", (1, 1, QC, T), "tensor_buffer_to_tensor<ios17>(input = a_q)")
        emit("kt", (1, 1, QC, T), "tensor_buffer_to_tensor<ios17>(input = b_k)")
        for n in ("q", "k"):
            emit(
                f"{n}h",
                (1, NH, HD, T),
                f"reshape(x = {n}t, shape = tensor<int32, [4]>([1, {NH}, {HD}, {T}]))",
            )
        emit(
            "sc",
            (1, NH, T, T),
            "matmul(transpose_x = bool(true), transpose_y = bool(false), x = qh, y = kh)",
        )
        emit(
            "o",
            (1, 1, NH * T, T),
            f"reshape(x = sc, shape = tensor<int32, [4]>([1, 1, {NH * T}, {T}]))",
        )
        sig, ins, out = f"{st_in} a_q, {st_in} b_k", [(QC, T), (QC, T)], (NH * T, T)
    elif test.startswith("ctx"):
        # v flat [QC, T], p flat [NH*T, T] (probabilities) -> ctx = v p^T per head -> [QC, T]
        st_p, _ = surface_type(NH * T, T)
        emit("vt", (1, 1, QC, T), "tensor_buffer_to_tensor<ios17>(input = a_v)")
        emit("pt", (1, 1, NH * T, T), "tensor_buffer_to_tensor<ios17>(input = b_p)")
        emit(
            "vh",
            (1, NH, HD, T),
            f"reshape(x = vt, shape = tensor<int32, [4]>([1, {NH}, {HD}, {T}]))",
        )
        emit(
            "ph",
            (1, NH, T, T),
            f"reshape(x = pt, shape = tensor<int32, [4]>([1, {NH}, {T}, {T}]))",
        )
        emit(
            "cx",
            (1, NH, HD, T),
            "matmul(transpose_x = bool(false), transpose_y = bool(true), x = vh, y = ph)",
        )
        emit(
            "o",
            (1, 1, QC, T),
            f"reshape(x = cx, shape = tensor<int32, [4]>([1, 1, {QC}, {T}]))",
        )
        sig, ins, out = f"{st_in} a_v, {st_p} b_p", [(QC, T), (NH * T, T)], (QC, T)
    elif test == "rope":
        off = blob.add(rotate_half_matrix(HD).astype(np.float16))
        emit("xt", (1, 1, QC, T), "tensor_buffer_to_tensor<ios17>(input = x)")
        emit(
            "xh",
            (1, NH, HD, T),
            f"reshape(x = xt, shape = tensor<int32, [4]>([1, {NH}, {HD}, {T}]))",
        )
        emit(
            "R",
            (1, 1, HD, HD),
            f'const()[name = string("R"), val = tensor<fp16, [1, 1, {HD}, {HD}]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({off})))]',
        )
        emit(
            "rt",
            (1, NH, HD, T),
            "matmul(transpose_x = bool(false), transpose_y = bool(false), x = R, y = xh)",
        )
        emit(
            "o",
            (1, 1, QC, T),
            f"reshape(x = rt, shape = tensor<int32, [4]>([1, 1, {QC}, {T}]))",
        )
        sig, ins, out = f"{st_in} x", [(QC, T)], (QC, T)
    else:
        raise SystemExit(f"unknown test {test}")
    so, strides = surface_type(*out)
    L.append(
        f"        {so} y = tensor_to_tensor_buffer<ios17>(input = o, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>({strides}));"
    )
    mil = (
        "program(1.3)\n{\n"
        + f"    func main<ios18>({sig}) {{\n"
        + "\n".join(L)
        + "\n    } -> (y);\n}\n"
    )
    return mil, blob.finish(), ins, out


def reference(test: str, xs: list[np.ndarray]) -> np.ndarray:
    f = [x.astype(np.float32) for x in xs]
    heads = lambda a: a.reshape(NH, HD, T)  # noqa: E731
    if test.startswith("scores"):
        q, k = heads(f[0]), heads(f[1])
        return np.einsum("hdq,hdk->hqk", q, k).reshape(NH * T, T)
    if test.startswith("ctx"):
        v, p = heads(f[0]), f[1].reshape(NH, T, T)
        return np.einsum("hdk,hqk->hdq", v, p).reshape(QC, T)
    return np.einsum("ij,hjt->hit", rotate_half_matrix(HD), heads(f[0])).reshape(QC, T)


def inputs(test: str, rng: np.random.Generator) -> list[np.ndarray]:
    g = lambda *s: rng.normal(0, 1, s).astype(np.float16)  # noqa: E731
    if test == "scores":
        return [g(QC, T), g(QC, T)]
    if (
        test == "scores_outlier"
    ):  # Qwen3's k after its head norm has a few channels 100x the rest
        k = g(QC, T)
        k[::HD] *= 100
        k[17::HD] *= 60
        return [g(QC, T), k]
    if test.startswith("ctx"):
        p = rng.random((NH, T, T)).astype(np.float32)
        p = (p / p.sum(-1, keepdims=True)).reshape(NH * T, T).astype(np.float16)
        v = g(QC, T)
        if test == "ctx_outlier":
            v[::HD] *= 100
        return [v, p]
    return [g(QC, T)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("test")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shape", default="16,128,128", help="heads,head_dim,tokens")
    a = ap.parse_args()
    set_shape(*(int(v) for v in a.shape.split(",")))
    if (
        a.test == "all"
    ):  # one process per test: a failed device call retires the native service for the process
        import subprocess

        shapes = (
            "16,128,128",
            "16,128,64",
            "16,128,256",
            "16,128,512",
            "32,64,128",
            "8,256,128",
        )
        rcs = [
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    t,
                    "--cache",
                    a.cache,
                    "--out",
                    a.out,
                    "--shape",
                    shape,
                ],
                timeout=300,
            ).returncode
            for shape in shapes
            for t in ("scores", "ctx")
        ]
        return 0 if any(r == 0 for r in rcs) else 2
    rng = np.random.default_rng(0)
    mil, blob, ins, out = program(a.test)
    xs = inputs(a.test, rng)
    want = reference(a.test, xs)
    rec = {
        "micro": a.test,
        "shape": a.shape,
        "want_absmax": round(float(np.abs(want).max()), 2),
        "want_std": round(float(want.std()), 3),
    }
    sess, why = NativeSession.try_create(mil, blob, ins, out, Path(a.cache))
    if sess is None:
        rec.update(ok=False, why=str(why)[:200])
        rc = 3
    else:
        with sess:
            for i, x in enumerate(xs):
                sess.copy_input(x, i)
            ms = sess.run()
            if ms is None:
                rec.update(ok=False, why=str(sess.reason)[:200])
                rc = 3
            else:
                y = sess.copy_output().astype(np.float32)
                e = np.abs(y - want)
                rec.update(
                    ok=True,
                    abs_err_max=round(float(e.max()), 4),
                    rel_err=round(
                        float(np.linalg.norm(y - want) / np.linalg.norm(want)), 5
                    ),
                    device_ms=round(ms, 3),
                )
                rc = 0
    with Path(a.out).open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
