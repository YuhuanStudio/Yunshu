"""Quantization comparison harness: task accuracy, long-context recall, decode speed and peak memory of one checkpoint on a real server.

    quant_eval.py --model DIR --out F.json --tasks mmlu_pro,gsm8k,humaneval,niah,speed [--mmlu-n 500] [--gsm-n 200] [--conc 8] [--limit N]

One server (isolated HOME, the harness's own source tree, production-like settings: speculative decode as the checkpoint ships it) is started,
every task runs against it with greedy sampling, and the per-item results are written to F.json so that two checkpoints can be compared
item by item (paired). Fails closed: a smoke request that does not answer, a request error rate above 2 %, or a task with no scored item exits
nonzero. The server is always killed on exit.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "reference/omlx/omlx/eval/data"
SEED = 20261208


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def extract_choice(text: str, letters: str) -> str | None:
    """The chosen option letter: the last 'answer is X' / 'Answer: X' statement, else None."""
    pat = rf"[Aa]nswer(?: is|:)?\s*[:\-]?\s*\(?\*{{0,2}}\(?([{letters}])\b"
    found = re.findall(pat, text)
    return found[-1] if found else None


def extract_number(text: str) -> str | None:
    """The final numeric answer: after '####' or the last number of the text; commas and a trailing '.' dropped."""
    m = re.findall(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not m:
        return None
    s = m[-1].replace(",", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    return str(int(v)) if v == int(v) else str(v)


def extract_code(text: str) -> str:
    """The last fenced python block of a reply, else the reply itself."""
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text


def sample_ids(n_total: int, n: int, seed: int = SEED) -> list[int]:
    return sorted(random.Random(seed).sample(range(n_total), min(n, n_total)))


def build_niah(
    haystack: str, n_chars: int, needles: int, seed: int
) -> tuple[str, dict[str, str]]:
    """A prompt of about ``n_chars`` of ``haystack`` with ``needles`` 'The access code of <name> is <7 digits>.' sentences at even depths."""
    rng = random.Random(seed)
    body = haystack[:n_chars]
    names = rng.sample(
        [
            "Aldous",
            "Brenna",
            "Cormac",
            "Delphine",
            "Evander",
            "Fiora",
            "Gideon",
            "Helena",
            "Ignatius",
            "Jocasta",
            "Konrad",
            "Lysandra",
        ],
        needles,
    )
    codes = {nm: f"{rng.randrange(10**6, 10**7)}" for nm in names}
    cuts = [int(len(body) * (i + 0.5) / needles) for i in range(needles)]
    out, last = [], 0
    for nm, cut in zip(names, cuts, strict=False):
        cut = body.rfind("\n", last, cut) if body.rfind("\n", last, cut) > last else cut
        out.append(body[last:cut])
        out.append(
            f"\n\nNote for the record: the access code of {nm} is {codes[nm]}.\n\n"
        )
        last = cut
    out.append(body[last:])
    q = (
        "Question: list the access codes of "
        + ", ".join(names)
        + ", exactly as stated in the text above, one per line as 'Name: code'."
    )
    return "".join(out) + "\n\n" + q, codes


def score_niah(reply: str, codes: dict[str, str]) -> int:
    return sum(1 for nm, c in codes.items() if re.search(rf"{nm}\W+{c}", reply))


# ----------------------------------------------------------------------------- server I/O


def post(url: str, path: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(
        url + path,
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": "Bearer k"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat(url: str, model: str, prompt: str, max_tokens: int) -> tuple[str, dict]:
    reply = post(
        url,
        "/v1/chat/completions",
        dict(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0,
            chat_template_kwargs={"enable_thinking": False},
        ),
    )
    msg = reply["choices"][0]["message"]
    return (msg.get("content") or ""), reply.get("usage") or {}


def stream_speed(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = dict(
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
    )
    req = urllib.request.Request(
        url + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": "Bearer k"},
    )
    t0 = time.perf_counter()
    first = last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            if d.get("choices") and d["choices"][0].get("text"):
                last = time.perf_counter()
                first = first or last
    n = int(usage.get("completion_tokens", 0))
    return dict(
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=n,
        ttft_s=round(first - t0, 3) if first else None,
        decode_tok_s=round((n - 1) / (last - first), 2)
        if first and last and last > first and n > 1
        else None,
    )


def metrics_peak(url: str) -> float | None:
    try:
        text = urllib.request.urlopen(url + "/metrics", timeout=30).read().decode()
    except Exception:
        return None
    m = re.search(r'yunshu_process_footprint_bytes\{type="peak"\}\s+([\d.e+]+)', text)
    return float(m.group(1)) / 2**30 if m else None


# ----------------------------------------------------------------------------- tasks


def run_pool(fn, items, conc: int, what: str) -> list:
    errs = 0

    def safe(it):
        nonlocal errs
        try:
            return fn(it)
        except Exception as exc:  # recorded as an error item, never as wrong
            errs += 1
            return dict(
                id=it if not isinstance(it, dict) else it.get("id"),
                error=repr(exc)[:200],
            )

    out = []
    with ThreadPoolExecutor(conc) as ex:
        for k, r in enumerate(ex.map(safe, items), 1):
            out.append(r)
            if k % 25 == 0:
                print(f"{what}: {k}/{len(items)} errors={errs}", flush=True)
    if errs > max(1, 0.02 * len(items)):
        raise RuntimeError(f"{what}: {errs}/{len(items)} requests failed")
    return out


def summarize(items: list[dict]) -> dict:
    ok = [i for i in items if "correct" in i]
    k = sum(i["correct"] for i in ok)
    lo, hi = wilson(k, len(ok))
    return dict(
        n=len(ok),
        correct=k,
        acc=round(k / len(ok), 4) if ok else None,
        ci95=[round(lo, 4), round(hi, 4)],
        errors=len(items) - len(ok),
    )


def task_mmlu_pro(url, model, args):
    rows = [
        json.loads(line)
        for line in (DATA / "mmlu_pro_test.jsonl").read_text().split("\n")
        if line.strip()
    ]
    ids = sample_ids(len(rows), args.limit or args.mmlu_n)
    part, parts = (int(x) for x in args.part.split("/"))
    ids = ids[part::parts]

    def one(i):
        r = rows[i]
        letters = "".join(r["labels"])
        opts = "\n".join(
            f"{lab}. {c}" for lab, c in zip(r["labels"], r["choices"], strict=False)
        )
        prompt = (
            f"The following is a multiple choice question about {r.get('subject', 'general knowledge')}. "
            f"Think step by step briefly, then finish with 'The answer is X' where X is one of {', '.join(letters)}.\n\n"
            f"Question: {r['question']}\n\nOptions:\n{opts}"
        )
        text, usage = chat(url, model, prompt, 1500)
        pick = extract_choice(text, letters)
        return dict(
            id=i,
            correct=int(pick == r["answer"]),
            pick=pick,
            tokens=usage.get("completion_tokens"),
            truncated=int((usage.get("completion_tokens") or 0) >= 1500),
        )

    return run_pool(one, ids, args.conc, "mmlu_pro")


def task_gsm8k(url, model, args):
    rows = [
        json.loads(line)
        for line in (DATA / "gsm8k_test.jsonl").read_text().split("\n")
        if line.strip()
    ]
    ids = sample_ids(len(rows), args.limit or args.gsm_n)

    def one(i):
        gold = extract_number("#### " + rows[i]["answer"].split("####")[-1])
        prompt = (
            rows[i]["question"]
            + "\n\nSolve step by step, then finish with a line '#### <number>'."
        )
        text, usage = chat(url, model, prompt, 1000)
        pick = extract_number(text)
        return dict(
            id=i,
            correct=int(pick is not None and pick == gold),
            pick=pick,
            gold=gold,
            tokens=usage.get("completion_tokens"),
        )

    return run_pool(one, ids, args.conc, "gsm8k")


def run_humaneval_case(code: str, row: dict, timeout: float = 20.0) -> bool:
    """Run the candidate with the benchmark's own check in a subprocess with a time limit (model-written code; throwaway cwd)."""
    prog = code + "\n\n" + row["test"] + f"\n\ncheck({row['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        try:
            r = subprocess.run(
                [sys.executable, "-I", "-c", prog],
                cwd=d,
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False
    return r.returncode == 0


def task_humaneval(url, model, args):
    rows = [
        json.loads(line)
        for line in (DATA / "humaneval.jsonl").read_text().split("\n")
        if line.strip()
    ]
    ids = list(range(len(rows)))[: args.limit or len(rows)]

    def one(i):
        r = rows[i]
        prompt = (
            "Complete this Python function. Reply with the full function in one ```python block.\n\n```python\n"
            + r["prompt"]
            + "```"
        )
        text, usage = chat(url, model, prompt, 1200)
        code = extract_code(text)
        if f"def {r['entry_point']}" not in code:
            code = r["prompt"] + code
        return dict(
            id=i,
            correct=int(run_humaneval_case(code, r)),
            tokens=usage.get("completion_tokens"),
        )

    return run_pool(one, ids, min(args.conc, 4), "humaneval")


MODEL_DIR = ""
_TOK: dict = {}


def hay_ids() -> list[int]:
    """The haystack as token ids of the served model's own tokenizer (so a prompt has the intended token count)."""
    if "ids" not in _TOK:
        from transformers import AutoTokenizer  # noqa: PLC0415

        sys.path.insert(0, str(REPO / "scripts"))
        from kldcap.capture import tokenizer_dir  # noqa: PLC0415

        _TOK["tok"] = AutoTokenizer.from_pretrained(tokenizer_dir(MODEL_DIR))
        _TOK["ids"] = _TOK["tok"](haystack_text(), add_special_tokens=False)[
            "input_ids"
        ]
    return _TOK["ids"]


def hay_slice(start: int, n: int) -> str:
    ids = hay_ids()
    start = min(start, max(0, len(ids) - n))
    return _TOK["tok"].decode(ids[start : start + n])


def haystack_text() -> str:
    sys.path.insert(0, str(REPO))
    from scripts.kldcap import corpus  # noqa: PLC0415

    ws = [w for w in corpus.load_texts() if w["group"] == "prose"]
    return "\n\n".join(w["text"] for w in ws)


def task_niah(url, model, args):
    out = []
    for target_tokens in (8000, 32000, 60000):
        for rep in range(3):
            body = hay_slice(rep * 997, target_tokens - 400)
            prompt, codes = build_niah(body, len(body), 5, SEED + target_tokens + rep)
            text, usage = chat(url, model, prompt, 200)
            out.append(
                dict(
                    id=f"{target_tokens}-{rep}",
                    target=target_tokens,
                    prompt_tokens=usage.get("prompt_tokens"),
                    found=score_niah(text, codes),
                    of=5,
                )
            )
            print(json.dumps(out[-1]), flush=True)
    return out


def task_speed(url, model, args):
    out = []
    for label, n in (("1k", 1000), ("32k", 32000)):
        runs = []
        prompt = (
            hay_slice(0, n)
            + "\n\nContinue this text in the same style for as long as you can:\n"
        )
        for rep in range(4):
            r = stream_speed(url, model, prompt, 256)
            r["rep"] = rep
            runs.append(r)
            print(json.dumps(dict(ctx=label, **r)), flush=True)
        good = [
            r["decode_tok_s"] for r in runs[1:] if r["decode_tok_s"]
        ]  # rep 0 warms kernels
        out.append(
            dict(
                id=label,
                runs=runs,
                decode_tok_s_median=statistics.median(good) if good else None,
                ttft_s_median=statistics.median(
                    [r["ttft_s"] for r in runs[1:] if r["ttft_s"]]
                ),
            )
        )
    return out


TASKS = dict(
    mmlu_pro=task_mmlu_pro,
    gsm8k=task_gsm8k,
    humaneval=task_humaneval,
    niah=task_niah,
    speed=task_speed,
)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", default="mmlu_pro,gsm8k,humaneval,niah,speed")
    p.add_argument("--mmlu-n", type=int, default=500)
    p.add_argument("--gsm-n", type=int, default=200)
    p.add_argument(
        "--part",
        default="0/1",
        help="k/n: every n-th sampled MMLU-Pro item starting at k",
    )
    p.add_argument("--conc", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="pilot: items per task")
    p.add_argument(
        "--set", action="append", default=[], help="extra YUNSHU_X=V server setting"
    )
    a = p.parse_args(argv)
    global MODEL_DIR
    MODEL_DIR = a.model

    sys.path.insert(0, str(REPO / "python"))
    from yunshu_verify.target import Server

    env = {
        "YUNSHU_APC_DISK": "0",
        "YUNSHU_APC_MEMORY_GB": "0",
        "YUNSHU_CONSOLE": "0",
        "YUNSHU_AUTH_DISABLED": "1",
        "YUNSHU_FOOTPRINT_SAMPLE_MS": "20",
    }
    env.update(dict(kv.split("=", 1) for kv in a.set))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix(".server.log")
    srv = Server(Path(a.model), env, log)
    result: dict = dict(model=a.model, tasks={}, started=time.strftime("%F %T"))
    rc = 0
    try:
        result["load_s"] = round(srv.wait_ready(), 1)
        text, _ = chat(srv.url, srv.model_id, "Say hi in one word.", 16)
        if not text.strip():
            raise RuntimeError("smoke request returned no text")
        for name in a.tasks.split(","):
            t0 = time.time()
            items = TASKS[name](srv.url, srv.model_id, a)
            summ = (
                summarize(items) if name in ("mmlu_pro", "gsm8k", "humaneval") else {}
            )
            if name in ("mmlu_pro", "gsm8k", "humaneval") and summ["n"] == 0:
                raise RuntimeError(f"{name}: no scored item")
            result["tasks"][name] = dict(
                summary=summ, items=items, wall_s=round(time.time() - t0, 1)
            )
            print(name, json.dumps(summ), flush=True)
            out.write_text(json.dumps(result))
        result["peak_footprint_gib"] = metrics_peak(srv.url)
        result["complete"] = True
    except Exception as exc:
        result["error"] = repr(exc)
        print("FAILED", repr(exc), file=sys.stderr, flush=True)
        rc = 1
    finally:
        srv.stop()
        out.write_text(json.dumps(result))
    return rc


if __name__ == "__main__":
    sys.exit(main())
