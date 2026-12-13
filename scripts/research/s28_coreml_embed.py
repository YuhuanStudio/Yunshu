"""SPEC-28 ANE arm: Qwen3-Embedding-0.6B as a fixed-shape Core ML program (fp16, CPU_AND_NE).

Convert: a small torch re-implementation of the Qwen3 decoder stack (RMSNorm with a 1/32 pre-scale so fp16 sums of squares do not
overflow on the model's large activations, q/k head norm, RoPE, GQA, causal mask as a constant, SwiGLU) -> torch.jit.trace ->
coremltools mlprogram. Inputs: token embeddings [B, L, 1024] (the lookup is done outside, the table stays out of the ANE graph) and a one-hot
of the last real token [B, L, 1]; the right-padded rows are fine because attention is causal. Output: L2-normalised [B, 1024].
Checks cosine against the HF model on CPU (fp32) over the 32 chunks. Run under the s28-coreml venv, through gpuq.

  s28_coreml_embed.py convert --out DIR     (builds DIR/embed.mlpackage, prints cosine of the traced torch vs HF)
  s28_coreml_embed.py bench   --out DIR     (loads CPU_AND_NE / CPU_ONLY / ALL, times 32 chunks, cosine vs HF fp32)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402

MODEL = str(host.MODELS_PRIMARY / "Qwen3-Embedding-0.6B")
RERANK_MODEL = str(host.MODELS_PRIMARY / "Qwen3-Reranker-0.6B")
KIND = "embed"
B, L, D, NL, NH, NKV, HD, FF = 8, 128, 1024, 28, 16, 8, 128, 3072
EPS = 1e-6
SCALE = 1.0 / 32.0

PARAGRAPH = (
    "The quarterly review covers three themes. First, the local inference server now answers most requests "
    "without leaving the machine, which cut the median response time and removed the per-token bill. Second, "
    "the retrieval index grew to forty thousand chunks, so reranking the top candidates matters more than "
    "embedding speed. Third, voice input and spoken replies must feel instant, because a pause longer than a "
    "second breaks the conversation. The next milestone is to run all of these beside the main model without "
    "slowing it down."
)
TEXTS = [PARAGRAPH + f" Chunk {i}." for i in range(32)]


def build_torch():
    import torch
    from safetensors.torch import load_file

    sd = load_file(f"{RERANK_MODEL if KIND == 'rerank' else MODEL}/model.safetensors")
    sd = {k.removeprefix("model."): v for k, v in sd.items()}

    class RMS(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.w = torch.nn.Parameter(w.float(), requires_grad=False)

        def forward(
            self, x
        ):  # x/32 keeps the fp16 sum of squares finite for activations up to ~1e3 * sqrt(D)
            s = x * SCALE
            return (
                s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + EPS * SCALE * SCALE)
            ) * self.w

    class Layer(torch.nn.Module):
        def __init__(self, i):
            super().__init__()
            p = f"layers.{i}."
            g = lambda k: sd[p + k].float()  # noqa: E731
            self.n1, self.n2 = (
                RMS(g("input_layernorm.weight")),
                RMS(g("post_attention_layernorm.weight")),
            )
            self.qn, self.kn = (
                RMS(g("self_attn.q_norm.weight")),
                RMS(g("self_attn.k_norm.weight")),
            )
            self.q = torch.nn.Linear(D, NH * HD, bias=False)
            self.k = torch.nn.Linear(D, NKV * HD, bias=False)
            self.v = torch.nn.Linear(D, NKV * HD, bias=False)
            self.o = torch.nn.Linear(NH * HD, D, bias=False)
            self.gate = torch.nn.Linear(D, FF, bias=False)
            self.up = torch.nn.Linear(D, FF, bias=False)
            self.down = torch.nn.Linear(FF, D, bias=False)
            for m, k in (
                (self.q, "self_attn.q_proj"),
                (self.k, "self_attn.k_proj"),
                (self.v, "self_attn.v_proj"),
                (self.o, "self_attn.o_proj"),
                (self.gate, "mlp.gate_proj"),
                (self.up, "mlp.up_proj"),
                (self.down, "mlp.down_proj"),
            ):
                m.weight = torch.nn.Parameter(g(k + ".weight"), requires_grad=False)

        def forward(self, x, cos, sin, mask):
            h = self.n1(x)
            b, n, _ = h.shape
            q = self.qn(self.q(h).view(b, n, NH, HD)).transpose(1, 2)
            k = self.kn(self.k(h).view(b, n, NKV, HD)).transpose(1, 2)
            v = self.v(h).view(b, n, NKV, HD).transpose(1, 2)

            def rot(t):
                t1, t2 = t[..., : HD // 2], t[..., HD // 2 :]
                return t * cos + torch.cat([-t2, t1], dim=-1) * sin

            q, k = rot(q), rot(k)
            k = k.repeat_interleave(NH // NKV, dim=1)
            v = v.repeat_interleave(NH // NKV, dim=1)
            att = (
                torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(HD) + mask, dim=-1)
                @ v
            )
            x = x + self.o(att.transpose(1, 2).reshape(b, n, NH * HD))
            h = self.n2(x)
            return x + self.down(torch.nn.functional.silu(self.gate(h)) * self.up(h))

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(Layer(i) for i in range(NL))
            self.norm = RMS(sd["norm.weight"])
            inv = 1.0 / (1_000_000.0 ** (torch.arange(0, HD, 2).float() / HD))
            fr = torch.outer(torch.arange(L).float(), inv)
            emb = torch.cat([fr, fr], dim=-1)
            if KIND == "rerank":
                from transformers import AutoTokenizer

                tk = AutoTokenizer.from_pretrained(RERANK_MODEL)
                ids = [tk.convert_tokens_to_ids("no"), tk.convert_tokens_to_ids("yes")]
                self.register_buffer("head", sd["embed_tokens.weight"].float()[ids])
            self.register_buffer("cos", emb.cos()[None, None])
            self.register_buffer("sin", emb.sin()[None, None])
            self.register_buffer(
                "mask", torch.triu(torch.full((L, L), -1e4), 1)[None, None]
            )

        def forward(self, x, last):
            for ly in self.layers:
                x = ly(x, self.cos, self.sin, self.mask)
            h = (self.norm(x) * last).sum(1)
            if KIND == "rerank":  # P(yes) from the tied embedding rows of "no" / "yes"
                return torch.softmax(h @ self.head.t(), dim=-1)[:, 1:2]
            return h * torch.rsqrt((h * h).sum(-1, keepdim=True) + 1e-12)

    return Net().eval(), sd["embed_tokens.weight"].float()


def tokenise(n_texts: list[str]):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = [tok.encode(t)[:L] for t in n_texts]
    return ids


def pack(ids, table):
    """Right-padded embeddings [n, L, D] and the one-hot of each row's last real token."""
    n = len(ids)
    x = np.zeros((n, L, D), np.float32)
    last = np.zeros((n, L, 1), np.float32)
    for i, row in enumerate(ids):
        x[i, : len(row)] = table[row]
        last[i, len(row) - 1, 0] = 1.0
    return x, last


def hf_reference(ids):
    import torch
    from transformers import AutoModel

    m = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
    out = []
    with torch.inference_mode():
        for row in ids:
            h = m(input_ids=torch.tensor([row])).last_hidden_state[0, -1]
            out.append(torch.nn.functional.normalize(h, dim=-1).numpy())
    return np.stack(out)


def cosines(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(1)


def convert(out: Path) -> int:
    import coremltools as ct
    import torch

    out.mkdir(parents=True, exist_ok=True)
    net, table = build_torch()
    ids = tokenise(TEXTS)
    print("token lengths", min(map(len, ids)), max(map(len, ids)), flush=True)
    x, last = pack(ids, table.numpy())
    ref = hf_reference(ids)
    with torch.inference_mode():
        got = np.concatenate(
            [
                net(
                    torch.from_numpy(x[i : i + B]), torch.from_numpy(last[i : i + B])
                ).numpy()
                for i in range(0, 32, B)
            ]
        )
    c = cosines(got, ref)
    print(
        json.dumps({"torch_vs_hf_cos_min": float(c.min()), "mean": float(c.mean())}),
        flush=True,
    )
    if c.min() < 0.999:
        print(
            "custom torch model disagrees with HF; refusing to convert", file=sys.stderr
        )
        return 2
    ex = (torch.from_numpy(x[:B]), torch.from_numpy(last[:B]))
    t0 = time.time()
    traced = torch.jit.trace(net, ex)
    ml = ct.convert(
        traced,
        inputs=[
            ct.TensorType("x", shape=(B, L, D), dtype=np.float16),
            ct.TensorType("last", shape=(B, L, 1), dtype=np.float16),
        ],
        outputs=[ct.TensorType("emb", dtype=np.float16)],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15,
        convert_to="mlprogram",
    )
    ml.save(str(out / "embed.mlpackage"))
    np.save(out / "table.npy", table.numpy().astype(np.float16))
    print(
        json.dumps({"converted": True, "convert_s": round(time.time() - t0, 1)}),
        flush=True,
    )
    return 0


def repair_manifests(pkg: Path) -> None:
    """gpuq stamps device / execution_device / remote_host into every JSON a job writes, which breaks an .mlpackage manifest."""
    for f in pkg.rglob("Manifest.json"):
        d = json.loads(f.read_text())

        def strip(o):
            if isinstance(o, dict):
                for k in ("device", "execution_device", "remote_host"):
                    if k in o and not isinstance(o[k], dict):
                        o.pop(k)
                for v in o.values():
                    strip(v)

        strip(d)
        f.write_text(json.dumps(d, indent=2))


def bench(out: Path) -> int:
    import coremltools as ct

    repair_manifests(out / "embed.mlpackage")

    table = np.load(out / "table.npy").astype(np.float32)
    ids = tokenise(TEXTS)
    x, last = pack(ids, table)
    ref = hf_reference(ids)
    res = {}
    for name, cu in (
        ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
        ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
        ("ALL", ct.ComputeUnit.ALL),
    ):
        t0 = time.time()
        m = ct.models.MLModel(str(out / "embed.mlpackage"), compute_units=cu)
        load_s = time.time() - t0

        def run():
            return np.concatenate(
                [
                    m.predict(
                        {
                            "x": x[i : i + B].astype(np.float16),
                            "last": last[i : i + B].astype(np.float16),
                        }
                    )["emb"]
                    for i in range(0, 32, B)
                ]
            ).astype(np.float32)

        got = run()  # first call compiles for the device
        lat = []
        for _ in range(6):
            t = time.time()
            got = run()
            lat.append(time.time() - t)
        c = cosines(got, ref)
        res[name] = {
            "load_s": round(load_s, 2),
            "p50_s": round(float(np.median(lat)), 4),
            "p95_s": round(float(np.percentile(lat, 95)), 4),
            "cos_min": round(float(c.min()), 5),
            "cos_mean": round(float(c.mean()), 5),
        }
        print(json.dumps({name: res[name]}), flush=True)
    (out / "bench.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"complete": True}), flush=True)
    return 0


RPREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
RSUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RINST = "Given a web search query, retrieve relevant passages that answer the query"


def rerank_prompts():
    docs = [f"{PARAGRAPH[: 60 + 7 * i]} item {i}" for i in range(20)]
    q = "voice replies must be instant"
    return [
        f"{RPREFIX}<Instruct>: {RINST}\n<Query>: {q}\n<Document>: {d}{RSUFFIX}"
        for d in docs
    ]


def rerank_ref(ids):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tk = AutoTokenizer.from_pretrained(RERANK_MODEL)
    m = AutoModelForCausalLM.from_pretrained(
        RERANK_MODEL, torch_dtype=torch.float32
    ).eval()
    no, yes = tk.convert_tokens_to_ids("no"), tk.convert_tokens_to_ids("yes")
    out = []
    with torch.inference_mode():
        for row in ids:
            lg = m(input_ids=torch.tensor([row])).logits[0, -1]
            out.append(float(torch.softmax(torch.stack([lg[no], lg[yes]]), 0)[1]))
    return np.array(out)


def rerank_main(mode: str, out: Path) -> int:
    global KIND, B, L
    KIND, B, L = "rerank", 4, 256
    import coremltools as ct
    import torch
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(RERANK_MODEL)
    ids = [tk.encode(t)[:L] for t in rerank_prompts()]
    print("rerank token lengths", min(map(len, ids)), max(map(len, ids)), flush=True)
    ref = rerank_ref(ids)
    out.mkdir(parents=True, exist_ok=True)
    if mode == "convert-rerank":
        net, table = build_torch()
        x, last = pack(ids, table.numpy())
        with torch.inference_mode():
            got = np.concatenate(
                [
                    net(
                        torch.from_numpy(x[i : i + B]),
                        torch.from_numpy(last[i : i + B]),
                    ).numpy()[:, 0]
                    for i in range(0, 20, B)
                ]
            )
        print(
            json.dumps({"torch_vs_hf_max_abs": float(np.abs(got - ref).max())}),
            flush=True,
        )
        if np.abs(got - ref).max() > 0.01:
            print("custom torch reranker disagrees with HF", file=sys.stderr)
            return 2
        traced = torch.jit.trace(
            net, (torch.from_numpy(x[:B]), torch.from_numpy(last[:B]))
        )
        ml = ct.convert(
            traced,
            inputs=[
                ct.TensorType("x", shape=(B, L, D), dtype=np.float16),
                ct.TensorType("last", shape=(B, L, 1), dtype=np.float16),
            ],
            outputs=[ct.TensorType("p", dtype=np.float16)],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=ct.target.macOS15,
            convert_to="mlprogram",
        )
        ml.save(str(out / "rerank.mlpackage"))
        np.save(out / "rerank_table.npy", table.numpy().astype(np.float16))
        print(json.dumps({"converted": True}), flush=True)
        return 0
    repair_manifests(out / "rerank.mlpackage")
    table = np.load(out / "rerank_table.npy").astype(np.float32)
    x, last = pack(ids, table)
    res = {}
    for name, cu in (
        ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
        ("CPU_ONLY", ct.ComputeUnit.CPU_ONLY),
        ("ALL", ct.ComputeUnit.ALL),
    ):
        m = ct.models.MLModel(str(out / "rerank.mlpackage"), compute_units=cu)

        def run():
            return np.concatenate(
                [
                    m.predict(
                        {
                            "x": x[i : i + B].astype(np.float16),
                            "last": last[i : i + B].astype(np.float16),
                        }
                    )["p"][:, 0]
                    for i in range(0, 20, B)
                ]
            ).astype(np.float32)

        got = run()
        lat = []
        for _ in range(6):
            t = time.time()
            got = run()
            lat.append(time.time() - t)
        rk = lambda v: list(np.argsort(-v))  # noqa: E731
        res[name] = {
            "p50_s": round(float(np.median(lat)), 4),
            "max_abs": round(float(np.abs(got - ref).max()), 5),
            "top3_same": rk(got)[:3] == rk(ref)[:3],
            "order_same": rk(got) == rk(ref),
        }
        print(json.dumps({name: res[name]}), flush=True)
    (out / "bench-rerank.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"complete": True}), flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "mode", choices=["convert", "bench", "convert-rerank", "bench-rerank"]
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode.endswith("rerank"):
        raise SystemExit(rerank_main(a.mode, Path(a.out)))
    raise SystemExit(
        convert(Path(a.out)) if a.mode == "convert" else bench(Path(a.out))
    )
