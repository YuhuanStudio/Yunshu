#!/usr/bin/env python3
"""Stray English words and Simplified characters in Traditional Chinese answers with the guard off and on: rate,
harm on code, speed (B-505).

One ``yunshu serve`` of this tree (HOME outside the output folder, loopback). The prompts are the SPEC-93 set plus
code requests written here; every arm is one request field. With the guard off, the logprobs tell how far below the
best Chinese token the English word was taken, which is what a penalty has to cover.

    python scripts/research/zh_guard_study.py MODEL_DIR --out FILE
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import argparse
import contextlib
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

TOPICS = [
    "基爾霍夫電流定律",
    "戴維寧等效電路",
    "交流阻抗與相位",
    "一階 RC 電路的暫態響應",
    "運算放大器的負回授",
    "二極體整流",
    "電晶體的偏壓",
    "頻率響應與共振",
    "條件機率與貝氏定理",
    "隨機變數的期望值與變異數",
    "常態分布",
    "最小平方法",
    "拉普拉斯轉換",
    "微分方程的初始條件",
    "傅立葉級數",
]
FORMS = [
    "請用繁體中文解釋{topic}，並舉一個具體例子。",
    "請為初學者撰寫關於{topic}的繁體中文講義。",
    "請用繁體中文一步步說明{topic}的基本概念和常見誤解。",
    "請用繁體中文整理{topic}的重點，並說明其工程應用。",
]
PROMPTS = [form.format(topic=topic) for topic in TOPICS for form in FORMS]
CODE_PROMPTS = [
    f"請用 Python 寫一個函式{task}，附上簡短的中文說明與使用範例。"
    for task in (
        "計算串列的中位數",
        "反轉鏈結串列",
        "解析 CSV 檔並加總某一欄",
        "以二分法求平方根",
        "統計字串中每個字元出現次數",
        "合併兩個已排序的串列",
    )
]
MASK = re.compile(
    r"```[\s\S]*?```|`[^`]*`|\$\$[\s\S]*?\$\$|\$[^$\n]*\$|\\\[[\s\S]*?\\\]|\\\([^\n]*?\\\)|\([^()]*\)|（[^（）]*）|https?://\S+"
)
HAN = r"一-鿿，。、：；！？「」『』"
STRAY = re.compile(
    rf"(?<=[{HAN}])[ \t]*([a-z]{{3,}})(?![A-Za-z0-9_./-])|(?<![A-Za-z0-9_./-])([a-z]{{3,}})[ \t]*(?=[{HAN}])"
)
CODE = re.compile(r"```[\s\S]*?```")
CJK = re.compile(r"[一-鿿]")
WORD = re.compile(r"^ ?[a-z]{3,}$")


def stray_words(text: str) -> list[str]:
    masked = MASK.sub(lambda m: " " * len(m.group()), text)
    return [a or b for a, b in STRAY.findall(masked)]


def _encodes(ch: str, codec: str) -> bool:
    try:
        ch.encode(codec)
    except UnicodeEncodeError:
        return False
    return True


def simplified(text: str) -> int:
    """Characters of the mainland set that neither Big5 has (the guard's own rule, so the count is checkable)."""
    return sum(
        "\u4e00" <= c <= "\u9fff"
        and _encodes(c, "gb2312")
        and not _encodes(c, "cp950")
        and not _encodes(c, "big5hkscs")
        for c in text
    )


def gaps(logprobs: list[dict]) -> list[float]:
    """At each English word token taken right after Chinese text: best Chinese alternative minus the word, in nats."""
    out, previous = [], ""
    for entry in logprobs:
        token = entry["token"]
        if WORD.match(token) and CJK.search(previous[-2:]):
            chinese = [
                t["logprob"]
                for t in entry.get("top_logprobs", [])
                if CJK.match(t["token"])
            ]
            if chinese:
                out.append(max(chinese) - entry["logprob"])
        if token.strip():
            previous = token
    return out


def summary(rows: list[dict]) -> str:
    lines = []
    for arm in sorted({r["penalty"] for r in rows}):
        for kind in ("prose", "code"):
            cell = [r for r in rows if r["penalty"] == arm and r["kind"] == kind]
            if not cell:
                continue
            speeds = [r["tps"] for r in cell if r["tps"]]
            lines.append(
                f"penalty {arm:>4} {kind:5s} answers {len(cell)}  with a stray word {sum(bool(r['stray']) for r in cell)}"
                f"  words {sum(len(r['stray']) for r in cell)}  with a simplified character {sum(bool(r['simplified']) for r in cell)}"
                f"  characters {sum(r['simplified'] for r in cell)}  tok/s {statistics.median(speeds) if speeds else 0:.1f}"
                f"  drafted {sum(r['drafted'] or 0 for r in cell)} accepted {sum(r['accepted'] or 0 for r in cell)}"
            )
    base = {
        (r["kind"], r["index"]): CODE.findall(r["answer"])
        for r in rows
        if r["penalty"] == 0
    }
    for arm in sorted({r["penalty"] for r in rows} - {0}):
        cells = [r for r in rows if r["penalty"] == arm and r["kind"] == "code"]
        same = sum(
            CODE.findall(r["answer"]) == base.get(("code", r["index"])) for r in cells
        )
        lines.append(
            f"penalty {arm:>4} code blocks identical to the guard off: {same}/{len(cells)}"
        )
    found = [g for r in rows for g in r.get("gaps", [])]
    if found:
        found.sort()
        lines.append(
            f"guard off: {len(found)} English words with a Chinese token among the top; gap in nats median "
            f"{statistics.median(found):.2f}, 90th percentile {found[int(0.9 * (len(found) - 1))]:.2f}"
        )
    return "\n".join(lines)


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.loads(response.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--penalties", default="0,4,8")
    ap.add_argument("--prompts", type=int, default=60)
    a = ap.parse_args()
    tree = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(
        {k: v for k, v in _hermetic.scrub()[0].items() if not k.startswith("YUNSHU_")},
        HOME=tempfile.mkdtemp(prefix="zh-home-"),
        PYTHONPATH=os.path.join(tree, "python"),
        YUNSHU_AUTH_DISABLED="true",
        YUNSHU_APC_DISK="0",
        HF_HUB_OFFLINE="1",
    )
    with open(a.out + ".server.log", "w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "yunshu_cli", "serve", "--model", a.model]
            + ["--host", "127.0.0.1", "--port", str(port), "--no-console"],
            cwd=tree,
            env=_hermetic.server_env(declared=env),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    url = f"http://127.0.0.1:{port}"
    rows: list = []
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited rc={proc.returncode}")
            try:
                urllib.request.urlopen(url + "/health/ready", timeout=2)
                break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        else:
            raise RuntimeError("server not ready")
        todo = [("prose", i, p) for i, p in enumerate(PROMPTS[: a.prompts])]
        todo += [("code", i, p) for i, p in enumerate(CODE_PROMPTS)]
        for penalty in (float(x) for x in a.penalties.split(",")):
            for kind, index, prompt in todo:
                body = {
                    "model": "m",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 600,
                    "seed": 93000 + index,
                    # code is compared across arms, so it is drawn greedily
                    **({"temperature": 0} if kind == "code" else {}),
                    "chat_template_kwargs": {"enable_thinking": False},
                    "chinese_english_penalty": penalty,
                }
                if penalty == 0 and kind == "prose":
                    body.update(logprobs=True, top_logprobs=10)
                reply = post(url, body)
                choice = reply["choices"][0]
                stats = reply.get("x_yunshu") or {}
                spec = stats.get("speculative") or {}
                answer = choice["message"].get("content") or ""
                print(
                    f"penalty {penalty} {kind} {index}: {reply['usage']['completion_tokens']} tokens",
                    flush=True,
                )
                rows.append(
                    {
                        "penalty": penalty,
                        "kind": kind,
                        "index": index,
                        "answer": answer,
                        "stray": stray_words(answer),
                        "simplified": simplified(answer),
                        "gaps": gaps(
                            (choice.get("logprobs") or {}).get("content") or []
                        ),
                        "tps": stats.get("decode_tps"),
                        "drafted": spec.get("drafted"),
                        "accepted": spec.get("accepted"),
                    }
                )
    finally:
        with contextlib.suppress(Exception):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        with open(a.out, "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
    print(summary(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
