"""SPEC-28 off-GPU arms (in this process, through gpuq): Apple Vision OCR (ANE / CPU-only) and torch-CPU embedding / rerank.

These run beside production's main LLM decode (the victim in s28_coexist.Runner). No MLX here. The same cell runner
reports the aux latency and the LLM tok/s kept. An arm whose tool is missing is a typed ``unavailable`` row, not a skip.

Quality against the GPU arm is recorded per call (CER for OCR, cosine for embeddings, rank agreement for rerank).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from s28_coexist import PARAGRAPH, Cell, cer, make_screenshot

from yunshu_verify import paths as host  # noqa: E402

VISION_BIN = str(host.BUILD_ROOT / "tmp/s28-bin/vision_ocr")
EMB_PATH = str(host.MODELS_PRIMARY / "Qwen3-Embedding-0.6B")
RERANK_PATH = str(host.MODELS_PRIMARY / "Qwen3-Reranker-0.6B")
CPU_THREADS = 6  # a background worker, not the whole machine


class UnavailableError(RuntimeError):
    """A typed 'this device cannot run this modality here' (never a silent skip)."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"unavailable:{code} {detail}".strip())
        self.code = code


class VisionOcr:
    def __init__(self, cpu_only: bool):
        if not Path(VISION_BIN).exists():
            raise UnavailableError("vision_helper_not_built", VISION_BIN)
        args = [VISION_BIN] + (["--cpu"] if cpu_only else [])
        self.p = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def run(self, path: Path) -> tuple[float, str]:
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write(f"{path}\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("vision helper exited")
        d = json.loads(line)
        if "error" in d:
            raise RuntimeError(d["error"])
        return d["ms"], d["text"]

    def close(self) -> None:
        if self.p.poll() is None:
            self.p.kill()


def _torch_cpu():
    import torch

    torch.set_num_threads(CPU_THREADS)
    return torch


class TorchEmbed:
    """Qwen3-Embedding-0.6B on the CPU: last-token pooling, L2 normalised (the model card's recipe)."""

    def __init__(self):
        torch = _torch_cpu()
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(EMB_PATH, padding_side="left")
        self.model = AutoModel.from_pretrained(
            EMB_PATH, torch_dtype=torch.float32
        ).eval()

    def run(self, texts: list[str]):
        t = self.torch
        with t.inference_mode():
            b = self.tok(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            h = self.model(**b).last_hidden_state[:, -1]
            return t.nn.functional.normalize(h, dim=-1)


class TorchRerank:
    """Qwen3-Reranker-0.6B on the CPU: P(yes) over the model card's judge prompt."""

    PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self):
        torch = _torch_cpu()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(RERANK_PATH, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            RERANK_PATH, torch_dtype=torch.float32
        ).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")

    def run(self, query: str, docs: list[str]) -> list[float]:
        t = self.torch
        inst = (
            "Given a web search query, retrieve relevant passages that answer the query"
        )
        texts = [
            f"{self.PREFIX}<Instruct>: {inst}\n<Query>: {query}\n<Document>: {d}{self.SUFFIX}"
            for d in docs
        ]
        with t.inference_mode():
            b = self.tok(
                texts,
                padding=True,
                truncation=True,
                max_length=1024,
                return_tensors="pt",
            )
            logits = self.model(**b).logits[:, -1, :]
            two = t.stack([logits[:, self.no], logits[:, self.yes]], dim=1)
            return t.softmax(two, dim=1)[:, 1].tolist()


COREML_DIR = host.BUILD_ROOT / "tmp/s28-coreml"


class CoreMLQwen:
    """The converted Qwen3 0.6B program (embedding or reranker) on CPU_AND_NE, fed with embeddings looked up here."""

    def __init__(self, kind: str):
        import numpy as np
        import s28_coreml_embed as ce

        pkg = COREML_DIR / (
            "embed.mlpackage" if kind == "embed" else "rerank.mlpackage"
        )
        if not pkg.exists():
            raise UnavailableError("coreml_package_missing", str(pkg))
        import coremltools as ct

        ce.repair_manifests(pkg)
        self.kind, self.ce, self.np = kind, ce, np
        if kind == "rerank":
            ce.KIND, ce.B, ce.L = "rerank", 4, 256
        self.table = np.load(
            COREML_DIR / ("table.npy" if kind == "embed" else "rerank_table.npy")
        ).astype(np.float32)
        self.m = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_AND_NE)
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(
            ce.MODEL if kind == "embed" else ce.RERANK_MODEL
        )

    def run(self, texts: list[str]):
        np, ce = self.np, self.ce
        ids = [self.tok.encode(t)[: ce.L] for t in texts]
        x, last = ce.pack(ids, self.table)
        out_name = "emb" if self.kind == "embed" else "p"
        outs = []
        for i in range(0, len(texts), ce.B):
            xb, lb = x[i : i + ce.B], last[i : i + ce.B]
            n = len(xb)
            if n < ce.B:  # the fixed batch: pad with empty rows
                pad = ce.B - n
                xb = np.concatenate([xb, np.zeros((pad, *xb.shape[1:]), xb.dtype)])
                lb = np.concatenate([lb, np.zeros((pad, *lb.shape[1:]), lb.dtype)])
                lb[n:, 0, 0] = 1.0
            o = self.m.predict(
                {"x": xb.astype(np.float16), "last": lb.astype(np.float16)}
            )[out_name]
            outs.append(np.asarray(o, dtype=np.float32)[:n])
        return np.concatenate(outs)


def coreml_cells(work: Path, prod, want) -> list[Cell]:
    """ANE embedding / rerank cells; the quality field is cosine (embedding) or rank agreement against production's GPU path."""
    cells: list[Cell] = []
    texts = [(PARAGRAPH + f" Chunk {i}.") for i in range(32)]
    name = "embedding:ane:CoreML-Qwen3-Embedding-0.6B"
    if want(name):
        st: dict = {}

        def warm():
            st["m"] = CoreMLQwen("embed")
            got = st["m"].run(texts)
            r = prod.http.post(
                "/v1/embeddings", json={"model": "Qwen3-Embedding-0.6B", "input": texts}
            )
            r.raise_for_status()
            import numpy as np

            gpu = np.array([d["embedding"] for d in r.json()["data"]], dtype=np.float32)
            gpu /= np.linalg.norm(gpu, axis=1, keepdims=True)
            got = got / np.linalg.norm(got, axis=1, keepdims=True)
            c = (gpu * got).sum(1)
            return {
                "cos_vs_gpu_min": float(c.min()),
                "cos_vs_gpu_mean": float(c.mean()),
            }

        cells.append(
            Cell(
                name,
                "embedding",
                "ane",
                lambda: {"dim": int(st["m"].run(texts).shape[1])},
                warm,
                reps=8,
                needs_free_gb=2,
            )
        )
    name = "rerank:ane:CoreML-Qwen3-Reranker-0.6B"
    if want(name):
        rs: dict = {}
        import s28_coreml_embed as ce

        prompts = ce.rerank_prompts()
        docs = [f"{PARAGRAPH[: 60 + 7 * i]} item {i}" for i in range(20)]

        def r_warm():
            rs["m"] = CoreMLQwen("rerank")
            got = rs["m"].run(prompts)[:, 0]
            r = prod.http.post(
                "/v1/rerank",
                json={
                    "model": "Qwen3-Reranker-0.6B",
                    "query": "voice replies must be instant",
                    "documents": docs,
                },
            )
            r.raise_for_status()
            res = r.json()["results"]
            gpu_order = [x["index"] for x in res]
            ane_order = [int(i) for i in (-got).argsort()]
            return {
                "top3_same": gpu_order[:3] == ane_order[:3],
                "order_same": gpu_order == ane_order,
                "gpu_top": gpu_order[:5],
                "ane_top": ane_order[:5],
            }

        cells.append(
            Cell(
                name,
                "rerank",
                "ane",
                lambda: {"n": len(rs["m"].run(prompts))},
                r_warm,
                reps=8,
                needs_free_gb=2,
            )
        )
    return cells


def arm_cells(arm: str, work: Path, only: set[str], prod=None) -> list[Cell]:
    cells: list[Cell] = []
    shot = work / "screenshot.png"
    shot_text = make_screenshot(shot)

    def want(name: str) -> bool:
        return not only or name.split(":")[0] in only or name in only

    if arm == "ane" and prod is not None:
        cells += coreml_cells(work, prod, want)

    if arm in ("ane", "cpu"):
        name = f"ocr:{arm}:AppleVision"
        if want(name):
            state: dict = {}

            def warm():
                state["v"] = VisionOcr(cpu_only=(arm == "cpu"))
                ms, text = state["v"].run(shot)
                return {"first_ms": round(ms, 1), "cer": round(cer(shot_text, text), 4)}

            def call():
                ms, text = state["v"].run(shot)
                return {
                    "vision_ms": round(ms, 1),
                    "cer": round(cer(shot_text, text), 4),
                }

            cells.append(Cell(name, "ocr", arm, call, warm, reps=8, needs_free_gb=1))
    if arm == "cpu":
        emb_texts = [(PARAGRAPH + f" Chunk {i}.") for i in range(32)]
        name = "embedding:cpu:Qwen3-Embedding-0.6B(torch-fp32)"
        if want(name):
            st: dict = {}

            def e_warm():
                st["m"] = TorchEmbed()
                st["ref"] = st["m"].run(emb_texts[:4])
                return {"loaded": True}

            def e_call():
                out = st["m"].run(emb_texts)
                return {"dim": int(out.shape[1])}

            cells.append(
                Cell(name, "embedding", "cpu", e_call, e_warm, reps=6, needs_free_gb=4)
            )
        name = "rerank:cpu:Qwen3-Reranker-0.6B(torch-fp32)"
        if want(name):
            rs: dict = {}
            docs = [f"{PARAGRAPH[: 60 + 7 * i]} item {i}" for i in range(20)]

            def r_warm():
                rs["m"] = TorchRerank()
                return {"loaded": True}

            def r_call():
                sc = rs["m"].run("voice replies must be instant", docs)
                order = sorted(range(len(sc)), key=lambda i: -sc[i])
                return {"top": order[:3]}

            cells.append(
                Cell(name, "rerank", "cpu", r_call, r_warm, reps=6, needs_free_gb=4)
            )
    return cells
