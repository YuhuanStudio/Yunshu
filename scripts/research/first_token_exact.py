"""B-575: one short tool prompt whose first answer token swings with the way the prompt was computed. What is right, and which operation moves it?

    first_token_exact.py exact  --model DIR --out DIR     exact float32, and every class of operation in bf16 alone (stock mlx-vlm kernels)
    first_token_exact.py served --model DIR --tree DIR --out DIR     a real server of TREE: cold, restored at 128 from its own and from other requests' checkpoints
    first_token_exact.py read   --out DIR                 the tables (numpy only)

``served`` also writes every checkpoint of 128 tokens the server stored (``ckpt-<case>-<n>.npz``), so that two of them can be compared array by array."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if (
    "serve-with-dumps" not in sys.argv[1:2]
):  # that process runs the engine of the tree it was given (PYTHONPATH)
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python")]

QUESTION = "台北現在天氣如何？"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather of a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
CUT = 128
LAST = 40
CLASSES = {  # class of operation -> the attribute of a decoder layer (or of its mlp) that does it
    "gdn": "linear_attn",
    "attention": "self_attn",
    "hyper": ("attn_hyper_connection", "mlp_hyper_connection"),
    "ple": "ple",
    "router": "mlp.gate",
    "experts": "mlp.switch_mlp",
}


def arrays_of(cache) -> dict:
    """name -> array of every array a list of layer caches holds."""
    import mlx.core as mx

    out = {}

    def walk(name, v):
        if isinstance(v, mx.array):
            out[name] = v
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(f"{name}.{i}", x)
        elif isinstance(v, dict):
            for k, x in v.items():
                walk(f"{name}.{k}", x)
        elif hasattr(v, "__dict__") and "cache" in type(v).__name__.lower():
            for k, x in vars(v).items():
                walk(f"{name}.{k}", x)

    for i, c in enumerate(cache):
        for k, v in vars(c).items():
            walk(f"{i:02d}.{type(c).__name__}.{k}", v)
    return out


def save_state(path: Path, cache, length: int) -> None:
    import mlx.core as mx
    import numpy as np

    got = {}
    for name, a in arrays_of(cache).items():
        if (
            a.ndim >= 3
            and name.split(".")[2] in ("keys", "values")
            and a.shape[2] >= length
        ):
            a = a[:, :, :length]
        got[name] = a.astype(mx.float32) if mx.issubdtype(a.dtype, mx.floating) else a
    mx.eval(got)
    np.savez(path, **{k: np.array(v) for k, v in got.items()})


# ---- exact, and one class at a time --------------------------------------------------------------------------------------------------


def exact(model: str, out: Path) -> int:
    os.environ["MLX_ENABLE_TF32"] = "0"
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from kldcap import capture, exactgdn, teacher
    from mlx_vlm import load
    from transformers import AutoTokenizer

    from yunshu_engine.arch.qwen4 import qwen4_chat

    tok = AutoTokenizer.from_pretrained(capture.tokenizer_dir(model))
    text = qwen4_chat.render(
        [{"role": "user", "content": QUESTION}],
        tools=TOOLS,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = [int(t) for t in tok.encode(text, add_special_tokens=False)]
    call = int(tok.encode("<tool_call>", add_special_tokens=False)[0])
    print(f"{len(ids)} tokens, <tool_call> is {call}", flush=True)
    net, _ = load(model)
    lm = net.language_model

    def clone(m):
        """The module with containers of its own over the same arrays."""
        new = copy.copy(m)
        for k, v in m.items():
            if isinstance(v, nn.Module):
                new[k] = clone(v)
            elif isinstance(v, list) and v and isinstance(v[0], nn.Module):
                new[k] = [clone(x) for x in v]
        return new

    low = [clone(layer) for layer in lm.model.layers]
    low_head = {k: clone(getattr(lm, k)) for k in ("lm_head",) if k in lm}
    # the exact attention and recurrence are patches of shared functions: switch them off while a bf16 module is called
    stock_sdpa = mx.fast.scaled_dot_product_attention
    capture.upcast_attention([0])
    exact_sdpa = mx.fast.scaled_dot_product_attention
    gdn = list(exactgdn.find_modules())
    before = [dict(vars(m)) for m in gdn]
    fast_before = getattr(mx.fast, "gated_delta_update", None)
    capture.exact_gdn(capture.detect_arch(model, decode=True))
    after = [dict(vars(m)) for m in gdn]
    fast_after = getattr(mx.fast, "gated_delta_update", None)
    teacher.widen(lm)

    def arithmetic(kind: str) -> None:
        mx.fast.scaled_dot_product_attention = (
            exact_sdpa if kind == "exact" else stock_sdpa
        )
        if fast_before is not None:
            mx.fast.gated_delta_update = fast_after if kind == "exact" else fast_before
        for m, state in zip(gdn, after if kind == "exact" else before, strict=True):
            for k, v in state.items():
                if vars(m).get(k) is not v:
                    setattr(m, k, v)

    bf, fp = mx.bfloat16, mx.float32

    def to(x, dtype):
        if isinstance(x, mx.array):
            return x.astype(dtype) if mx.issubdtype(x.dtype, mx.floating) else x
        if isinstance(x, (list, tuple)):
            return type(x)(to(y, dtype) for y in x)
        return x

    class Low(nn.Module):
        """A bf16 module in an exact model: inputs rounded, stock kernels, outputs widened. Its cache is its own."""

        def __init__(self, inner):
            super().__init__()
            object.__setattr__(self, "inner", inner)

        def __call__(self, *args, **kw):
            arithmetic("stock")
            try:
                got = self.inner(
                    *to(args, bf),
                    **{k: v if k == "cache" else to(v, bf) for k, v in kw.items()},
                )
            finally:
                arithmetic("exact")
            return to(got, fp)

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, "inner"), name)

    def places(cls):
        for i, layer in enumerate(lm.model.layers):
            for path in (
                (CLASSES[cls],) if isinstance(CLASSES[cls], str) else CLASSES[cls]
            ):
                holder, source = layer, low[i]
                *up, name = path.split(".")
                for u in up:
                    holder, source = getattr(holder, u, None), getattr(source, u, None)
                if holder is not None and name in holder:
                    yield holder, source, name

    routed: list = []

    def watch_router(on: bool) -> None:
        """Which experts every layer picks (sorted ids per position)."""
        original = getattr(mx, "_first_token_argpartition", None) or mx.argpartition
        mx._first_token_argpartition = original

        def picked(a, *args, **kw):
            got = original(a, *args, **kw)
            kth = kw.get("kth", args[0] if args else None)
            if a.shape[-1] == 256 and kth is not None:
                k = -kth if kth < 0 else kth + 1
                sel = got[..., -k:] if kth < 0 else got[..., :k]
                routed.append(np.sort(np.array(sel).reshape(-1, k), axis=-1))
            return got

        mx.argpartition = picked if on else original

    def run(cuts=(), nudge=False, head_low=False):
        routed.clear()
        watch_router(True)
        cache = lm.make_cache()
        edges = [0, *cuts, len(ids)]
        rows = []
        for a, b in zip(edges, edges[1:], strict=False):
            tokens = mx.array([ids[a:b]])
            extra = {}
            if nudge:
                emb = lm.model.embed_tokens(tokens)
                extra["inputs_embeds"] = (emb.view(mx.uint32) + 1).view(fp)
            got = lm(tokens, cache=cache, **extra)
            lg = (got.logits if hasattr(got, "logits") else got)[0].astype(fp)
            rows.append(lg - mx.logsumexp(lg, axis=-1, keepdims=True))
            mx.eval(rows[-1])
        watch_router(False)
        lp = np.array(mx.concatenate(rows))[-LAST:]
        layers = len(lm.model.layers)
        picks = (
            [np.concatenate(routed[i::layers]) for i in range(layers)]
            if len(routed) == layers * (len(edges) - 1)
            else []
        )
        return lp, picks, cache

    base, base_picks, _ = run()
    table = []

    def note(name, got):
        lp, picks, _ = got
        p = np.exp(lp[-1])
        kl = (np.exp(base) * (base - lp)).sum(-1)
        top = np.argsort(-lp[-1])[:5]
        flips = (
            [
                int((a != b).any(-1).sum())
                for a, b in zip(base_picks, picks, strict=False)
            ]
            if len(picks) == len(base_picks)
            else []
        )
        last = (
            [
                i
                for i, (a, b) in enumerate(zip(base_picks, picks, strict=False))
                if (a[-1] != b[-1]).any()
            ]
            if flips
            else []
        )
        row = dict(
            name=name,
            p_call=float(p[call]),
            kl_last=float(kl[-1]),
            kl_mean40=float(kl.mean()),
            kl_max40=float(kl.max()),
            top=[(tok.decode([int(t)]), round(float(p[t]), 3)) for t in top],
            flips=sum(flips),
            flips_last=last,
        )
        table.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        (out / "exact.json").write_text(json.dumps(table, ensure_ascii=False, indent=1))

    note("exact, one span", (base, base_picks, None))
    np.savez(out / "exact_last40.npz", lp=base.astype(np.float32))
    note("exact, cut at 128", run((CUT,)))
    note("exact, cut at 64 and 128", run((64, CUT)))
    note("exact, input moved by one unit", run(nudge=True))
    for cls in CLASSES:
        changed = [(h, s, n, getattr(h, n)) for h, s, n in places(cls)]
        for h, s, n, _ in changed:
            h[n] = Low(getattr(s, n))
        note(f"only {cls} in bf16, one span ({len(changed)} modules)", run())
        note(f"only {cls} in bf16, cut at 128", run((CUT,)))
        for h, _, n, old in changed:
            h[n] = old
    # everything as mlx-vlm serves it, and one class exact
    whole = {k: list(places(k)) for k in CLASSES}
    kept = [(h, n, getattr(h, n)) for k in CLASSES for h, _, n in whole[k]]
    for k in CLASSES:
        for h, s, n in whole[k]:
            h[n] = Low(getattr(s, n))
    note("all classes in bf16 (residual sum exact), one span", run())
    note("all classes in bf16 (residual sum exact), cut at 128", run((CUT,)))
    exact_of = {(id(h), n): old for h, n, old in kept}
    for k in CLASSES:
        for h, _, n in whole[k]:
            h[n] = exact_of[id(h), n]
        note(f"all but {k} in bf16, one span", run())
        note(f"all but {k} in bf16, cut at 128", run((CUT,)))
        for h, s, n in whole[k]:
            h[n] = Low(getattr(s, n))
    for h, n, old in kept:
        h[n] = old
    # the state at 128, exact: what a stored checkpoint should hold
    cache = lm.make_cache()
    got = lm(mx.array([ids[:CUT]]), cache=cache)
    mx.eval(got.logits if hasattr(got, "logits") else got)
    save_state(out / "state-exact.npz", cache, CUT)
    assert low_head is not None
    print("DONE", flush=True)
    return 0


# ---- a real server -------------------------------------------------------------------------------------------------------------------


def serve_with_dumps(args: list[str]) -> int:
    """The server process: every stored checkpoint of ``CUT`` tokens is also written to ``FT_OUT``."""
    from yunshu_engine import apc_manager

    out = Path(os.environ["FT_OUT"])
    original = apc_manager.YunshuAPCManager.store_exact_cache
    n = [0]

    def store(self, token_ids, prompt_cache, **kw):
        if len(token_ids) == CUT:
            n[0] += 1
            save_state(
                out / f"ckpt-{os.environ['FT_CASE']}-{n[0]}.npz", prompt_cache, CUT
            )
        return original(self, token_ids, prompt_cache, **kw)

    apc_manager.YunshuAPCManager.store_exact_cache = store
    from yunshu_cli import main as cli

    sys.argv = [sys.argv[0], *args]
    cli()
    return 0


def ask(url: str, model: str, question: str, *, thinking=False, headers=None) -> dict:
    body = dict(
        model=model,
        max_tokens=1,
        temperature=0,
        logprobs=True,
        top_logprobs=20,
        chat_template_kwargs={"enable_thinking": thinking},
        tools=TOOLS,
        messages=[{"role": "user", "content": question}],
    )
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {
            "Content-Type": "application/json",
            "Authorization": "Bearer k",
            **(headers or {}),
        },
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        reply = json.load(r)
    top = ((reply["choices"][0].get("logprobs") or {}).get("content") or [{}])[0].get(
        "top_logprobs"
    ) or []
    p = {t["token"]: math.exp(t["logprob"]) for t in top}
    usage = reply["usage"]
    return dict(
        tokens=usage["prompt_tokens"],
        cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
        p_call=round(p.get("<tool_call>", 0.0), 4),
        top=[(k, round(v, 3)) for k, v in list(p.items())[:5]],
    )


FILLER = "請先讀這段話再回答。天氣預報由氣象站的觀測、衛星影像和數值模式合成，預報的時間越長，誤差越大。"
CASES = {  # the requests before the question that fill the cache; each case has a server and a home of its own
    "own": [],
    "short": ["你好"],
    "longer": [FILLER + QUESTION],
    "long600": [FILLER * 14 + QUESTION],
    "long3000": [FILLER * 70 + QUESTION],
    "rounds8": [f"第{i}輪：{FILLER * i}{QUESTION}" for i in range(1, 9)],
}


def served(model: str, tree: Path, out: Path) -> int:
    from yunshu_verify.target import Server

    rows = (
        json.loads((out / "served.json").read_text())
        if (out / "served.json").is_file()
        else []
    )
    label = tree.name
    for case, before in CASES.items():
        env = {
            "PYTHONPATH": f"{tree / 'python'}:{tree}",
            "FT_OUT": str(out),
            "FT_CASE": f"{label}-{case}",
        }
        argv = [
            sys.executable,
            str(Path(__file__).resolve()),
            "serve-with-dumps",
            "serve",
            "-m",
            model,
            "--host",
            "127.0.0.1",
        ]
        for kv in (
            "YUNSHU_CONSOLE=0",
            "YUNSHU_AUTH_DISABLED=1",
            "YUNSHU_APC_DISK=0",
            "YUNSHU_APC_MEMORY_GB=4",
        ):
            argv += ["--set", kv]
        home = out / f"home-{label}-{case}"
        home.mkdir(parents=True, exist_ok=True)
        srv = Server(
            Path(model),
            {},
            out / f"server-{label}-{case}.log",
            argv=[*argv, "--port"],
            proc_env=env,
            home=str(home),
        )
        srv.wait_ready()
        try:
            for q in before:
                rows.append(
                    dict(
                        tree=label,
                        case=case,
                        step="before",
                        **ask(srv.url, srv.model_id, q),
                    )
                )
            if (
                case == "own"
            ):  # does a request with thinking on leave a checkpoint this one can take?
                off = {"X-Yunshu-Cache": "off", "X-Yunshu-Cache-Store": "off"}
                for _ in range(2):
                    rows.append(
                        dict(
                            tree=label,
                            case=case,
                            step="cold",
                            **ask(srv.url, srv.model_id, QUESTION, headers=off),
                        )
                    )
                rows.append(
                    dict(
                        tree=label,
                        case=case,
                        step="thinking on",
                        **ask(srv.url, srv.model_id, QUESTION, thinking=True),
                    )
                )
            for i in range(3):
                rows.append(
                    dict(
                        tree=label,
                        case=case,
                        step=f"question {i + 1}",
                        **ask(srv.url, srv.model_id, QUESTION),
                    )
                )
        finally:
            srv.stop(graceful=False)
        for r in rows[-14:]:
            if r["case"] == case and r["tree"] == label:
                print(json.dumps(r, ensure_ascii=False), flush=True)
        (out / "served.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        subprocess.run(["rm", "-rf", str(home)], check=False)
    return 0


# ---- reading --------------------------------------------------------------------------------------------------------------------------


def read(out: Path) -> int:
    import numpy as np

    if (out / "exact.json").is_file():
        for r in json.loads((out / "exact.json").read_text()):
            print(
                f"{r['name'][:62]:62} P(call) {r['p_call']:.3f}  KL last {r['kl_last']:.3f}  mean of 40 {r['kl_mean40']:.4f}  expert sets changed {r['flips']:5d}, at the last token in layers {r['flips_last']}  {r['top'][:3]}"
            )
    if (out / "served.json").is_file():
        for r in json.loads((out / "served.json").read_text()):
            print(
                f"{r['tree']:12}{r['case']:10}{r['step']:12} {r['tokens']:5d} tokens, {r['cached']:4d} cached  P(call) {r['p_call']:.3f}  {r['top'][:3]}"
            )
    files = sorted(out.glob("ckpt-*.npz"))
    if not files:
        return 0
    load = {f.stem: dict(np.load(f)) for f in files}
    truth = (
        dict(np.load(out / "state-exact.npz"))
        if (out / "state-exact.npz").is_file()
        else {}
    )
    first = next((k for k in load if "-own-" in k), next(iter(load)))

    def far(a, b):
        """kind of array -> (median, largest) relative distance over the layers, and the layers whose shapes or integers differ."""
        kinds: dict = {}
        odd = []
        for name, x in a.items():
            y = b.get(name)
            layer, *rest = name.split(".")
            if y is None or y.shape != x.shape:
                odd.append(name)
                continue
            if not np.issubdtype(x.dtype, np.floating):
                if not np.array_equal(x, y):
                    odd.append(name)
                continue
            norm = float(np.linalg.norm(y)) or 1.0
            kinds.setdefault(".".join(rest[1:]), []).append(
                (float(np.linalg.norm(x - y)) / norm, int(layer))
            )
        return {
            k: (float(np.median([d for d, _ in v])), max(v)) for k, v in kinds.items()
        }, odd

    for name, state in load.items():
        for label, other in ((first, load[first]), ("exact", truth)):
            if other is state or not other:
                continue
            kinds, odd = far(state, other)
            print(
                f"{name} against {label}: "
                + "  ".join(
                    f"{k} {m:.1e} (largest {w:.1e} in layer {i})"
                    for k, (m, (w, i)) in sorted(kinds.items())
                )
                + (f"  OTHER SHAPE OR INTEGERS: {odd[:6]}" if odd else "")
            )
    return 0


def main() -> int:
    if sys.argv[1:2] == ["serve-with-dumps"]:
        return serve_with_dumps(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=("exact", "served", "read"))
    p.add_argument("--model")
    p.add_argument("--tree", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "read":
        return read(a.out)
    return (
        exact(a.model, a.out)
        if a.what == "exact"
        else served(a.model, a.tree.resolve(), a.out)
    )


if __name__ == "__main__":
    sys.exit(main())
