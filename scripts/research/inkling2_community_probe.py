"""Which official tensor is each community (oQ4e-style, `model.layers.N.attn.in_proj`) tensor? Numpy only, CPU, no framework import.

    inkling2_community_probe.py OFFICIAL_DIR COMMUNITY_DIR

Reads safetensors by byte range, dequantizes the affine 8-bit attention matrices of the community build and compares row blocks with the official
bf16 projections (correlation), so the row order of the fused `in_proj` / `q_proj` / `k_proj` matrices, the controller tensor layouts, the conv
layouts and the NVFP4 outer-scale convention are read off the data instead of guessed."""

from __future__ import annotations

import glob
import json
import struct
import sys
from pathlib import Path

import numpy as np


class Store:
    def __init__(self, root: str):
        self.index: dict[str, tuple[str, dict, int]] = {}
        for f in sorted(glob.glob(str(Path(root) / "*.safetensors"))):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            for k, v in header.items():
                if k != "__metadata__":
                    self.index[k] = (f, v, 8 + n)

    def get(self, key: str) -> np.ndarray:
        f, meta, base = self.index[key]
        a, b = meta["data_offsets"]
        with open(f, "rb") as fh:
            fh.seek(base + a)
            raw = fh.read(b - a)
        dt = meta["dtype"]
        shape = meta["shape"]
        if dt == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape)
        np_dt = {
            "F32": np.float32,
            "U32": np.uint32,
            "U8": np.uint8,
            "F16": np.float16,
        }.get(dt)
        if np_dt is None:
            return np.frombuffer(raw, dtype=np.uint8).reshape(
                shape
            )  # F8_E4M3 as raw bytes
        return np.frombuffer(raw, dtype=np_dt).reshape(shape)


def dequant_affine(w, scales, biases, bits=8, group=64):
    per = 32 // bits
    rows = w.shape[0]
    codes = (
        np.stack([(w >> (bits * i)) & ((1 << bits) - 1) for i in range(per)], axis=-1)
        .reshape(rows, -1)
        .astype(np.float32)
    )
    s = np.repeat(scales, group, axis=1)
    b = np.repeat(biases, group, axis=1)
    return codes * s + b


def corr(a, b):
    a = a.reshape(-1) - a.mean()
    b = b.reshape(-1) - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main() -> int:
    off, com = Store(sys.argv[1]), Store(sys.argv[2])
    # --- fused projection row order
    names = {
        "q": "wq_du",
        "k": "wk_dv",
        "v": "wv_dv",
        "r": "wr_du",
        "gate": "gate_attn",
        "sink": "attn_sink_proj",
    }
    for layer in (0, 11):
        p = f"model.layers.{layer}.attn."
        o = f"model.llm.layers.{layer}.attn."
        if layer == 0:
            keys = ["in_proj"]
        else:
            keys = ["q_proj", "k_proj", "v_proj"]
        for key in keys:
            m = dequant_affine(
                com.get(p + key + ".weight"),
                com.get(p + key + ".scales").astype(np.float32),
                com.get(p + key + ".biases").astype(np.float32),
            )
            print(f"COMMUNITY layer {layer} {key}: dequantized {m.shape}")
            at = 0
            # slide a window through the rows matching each official matrix by shape and best correlation
            for n, off_name in names.items():
                ref = off.get(o + off_name + ".weight")
                rows = ref.shape[0]
                best = max(
                    (
                        (corr(m[s : s + rows], ref), s)
                        for s in range(0, m.shape[0] - rows + 1, 8 if rows > 100 else 1)
                    ),
                    default=(0, -1),
                )
                print(
                    f"  official {n:5s} ({rows} rows): best row offset {best[1]} corr {best[0]:.4f}"
                )
            _ = at
    # --- o_proj, controllers, convs, queries
    ref = off.get("model.llm.layers.0.attn.wo_ud.weight")
    m = dequant_affine(
        com.get("model.layers.0.attn.o_proj.weight"),
        com.get("model.layers.0.attn.o_proj.scales").astype(np.float32),
        com.get("model.layers.0.attn.o_proj.biases").astype(np.float32),
    )
    print("o_proj corr", corr(m, ref))
    ld = com.get("model.layers.11.loop_down")
    lgf = com.get("model.layers.11.loop_gain_forget")
    print("loop_down", ld.shape, "loop_gain_forget", lgf.shape)
    for ci, cname in enumerate(("attn", "k", "v", "mlp")):
        down = off.get(f"model.llm.layers.11.controllers.{cname}.down_weight").astype(
            np.float32
        )
        forget = off.get(
            f"model.llm.layers.11.controllers.{cname}.forget_weight"
        ).astype(np.float32)
        gain = off.get(f"model.llm.layers.11.controllers.{cname}.gain_weight").astype(
            np.float32
        )
        res = []
        for c in range(4):
            d = ld[c].transpose(2, 0, 1).reshape(64, -1)
            res.append(("down", c, corr(d, down)))
            res.append(("forget", c, corr(lgf[c][:, :2304].T, forget)))
            res.append(("gain", c, corr(lgf[c][:, 2304:].T, gain)))
            res.append(("forget2", c, corr(lgf[c][:, 2304:].T, forget)))
            res.append(("gain2", c, corr(lgf[c][:, :2304].T, gain)))
        top = sorted(res, key=lambda r: -r[2])[:4]
        print(
            f"controller {cname}: best matches {[(n, c, round(v, 4)) for n, c, v in top]}"
        )
    for ck, ok in (
        ("model.layers.0.attn_conv", "model.llm.layers.0.attn_sconv.weight"),
        ("model.layers.0.mlp_conv", "model.llm.layers.0.mlp_sconv.weight"),
        ("model.layers.0.attn.k_conv", "model.llm.layers.0.attn.k_sconv.weight"),
        ("model.layers.11.attn.k_static", "model.llm.layers.11.attn.k_sconv.static_w"),
    ):
        a, b = com.get(ck).astype(np.float32), off.get(ok).astype(np.float32)
        print(
            ck,
            a.shape,
            b.shape,
            "same after reshape:",
            bool(np.array_equal(a.reshape(-1), b.reshape(-1))),
        )
    # --- 32 extra rows of k_proj = the dynamic conv's weight_proj
    m = dequant_affine(
        com.get("model.layers.11.attn.k_proj.weight"),
        com.get("model.layers.11.attn.k_proj.scales").astype(np.float32),
        com.get("model.layers.11.attn.k_proj.biases").astype(np.float32),
    )
    ref = off.get("model.llm.layers.11.attn.k_sconv.weight_proj")
    print("k_proj rows 1024:1056 vs k_sconv.weight_proj corr", corr(m[1024:1056], ref))
    # --- message queries
    mq = com.get("model.layers.10.loop_message.query")
    a = off.get("model.llm.middle_cycle_cross_pass_queries").reshape(-1, 2, 2304)
    kv = off.get("model.llm.middle_cycle_cross_pass_kv_queries").reshape(-1, 2, 2304)
    internal = np.concatenate([a[:, :1], kv, a[:, 1:]], axis=1)
    print(
        "loop_message.query layer 10 equals internal message_queries[4] in order:",
        bool(np.allclose(mq, internal[4])),
    )
    # --- NVFP4 expert tensors: same bits? outer-scale convention
    cw = com.get("model.layers.0.mlp.experts.w13.weight")
    ow = off.get("model.llm.layers.0.mlp.experts.w13_weight")
    print(
        "w13 weight identical bits:",
        bool(np.array_equal(cw.view(np.uint8).reshape(ow.shape), ow)),
    )
    cs = com.get("model.layers.0.mlp.experts.w13.scales")
    os_ = off.get("model.llm.layers.0.mlp.experts.w13_weight_scale")
    print(
        "w13 scales identical bits:", bool(np.array_equal(cs.reshape(os_.shape), os_))
    )
    gs = com.get("model.layers.0.mlp.experts.w13.global_scale")
    amax = off.get("model.llm.layers.0.mlp.experts.w13_weight_amax")
    den = off.get("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator")
    print(
        "global_scale[:3]",
        gs[:3],
        "amax[:3]",
        amax[:3],
        "denominator",
        den,
        "ratio gs/(amax/den)[:3]",
        (gs / (amax / den))[:3],
        "gs*(amax/den)[:3]",
        (gs * (amax / den))[:3],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
