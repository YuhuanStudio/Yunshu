"""Window vs one-row bitwise at Nemotron-3-Nano-scale dims for ops with no module hook: conv1d, gate matmul, gather_qmm experts."""

import mlx.core as mx
import mlx.nn as nn

H, CONV, EXPERTS, LAT, INTER = 2688, 6144, 128, 1024, 1856
mx.random.seed(1)
conv = nn.Conv1d(CONV, CONV, 4, padding=0, groups=CONV, bias=True)
conv.weight = (mx.random.normal(conv.weight.shape) * 0.3).astype(mx.bfloat16)
conv.bias = mx.random.normal(conv.bias.shape).astype(mx.bfloat16)
gw = (mx.random.normal((EXPERTS, H)) * 0.05).astype(mx.bfloat16)
w = (mx.random.normal((EXPERTS, INTER, LAT)) * 0.05).astype(mx.bfloat16)
wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
for t in (2, 4, 8):
    xs = mx.random.normal((1, t + 3, CONV)).astype(mx.bfloat16)
    full = conv(xs)
    rows = mx.concatenate([conv(xs[:, i : i + 4]) for i in range(t)], axis=1)
    x = mx.random.normal((1, t, H)).astype(mx.bfloat16)
    g = x @ gw.T
    g1 = mx.concatenate([x[:, i : i + 1] @ gw.T for i in range(t)], axis=1)
    xe = mx.random.normal((1, t, 1, 1, LAT)).astype(mx.bfloat16)
    idx = mx.random.randint(0, EXPERTS, (1, t, 6)).astype(mx.uint32)
    ge = mx.gather_qmm(
        xe, wq, sc, bi, rhs_indices=idx, transpose=True, group_size=64, bits=4
    )
    ge1 = mx.concatenate(
        [
            mx.gather_qmm(
                xe[:, i : i + 1],
                wq,
                sc,
                bi,
                rhs_indices=idx[:, i : i + 1],
                transpose=True,
                group_size=64,
                bits=4,
            )
            for i in range(t)
        ],
        axis=1,
    )
    mx.eval(full, rows, g, g1, ge, ge1)
    print(
        t,
        "conv",
        bool(mx.array_equal(full, rows)),
        "gate",
        bool(mx.array_equal(g, g1)),
        "experts",
        bool(mx.array_equal(ge, ge1)),
        flush=True,
    )
