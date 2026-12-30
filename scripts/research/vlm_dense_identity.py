"""Token identity of a vision-language checkpoint's text stack across engine trees (generic layer vs dense layer), text-only and with an image.

One tree per run (``--tree``): a server on the checkpoint, greedy requests with logprobs: three text prompts alone, the same three beside each other
(concurrent), and an image prompt (a generated PNG as a data URL) alone and beside a text prompt. The run records each reply's text, token count and
per-token logprobs, and the served layer (the ``Dense layer: engaged`` / ``not applicable`` log line). ``--compare A.json B.json`` checks the two arms:
identical text for every request (a mismatch is a FAIL), logprobs within ``--lp-tol`` (default 1e-3), and reports which arm served which layer.

    gpuq submit --label vlmdense-generic --priority 6 --mem-gb 8 -- python scripts/research/vlm_dense_identity.py MODEL --tree TREE_A --out A.json
    gpuq submit --label vlmdense-dense   --priority 6 --mem-gb 8 -- python scripts/research/vlm_dense_identity.py MODEL --tree TREE_B --out B.json
    python scripts/research/vlm_dense_identity.py --compare A.json B.json

Fails closed: an incomplete reply, an empty reply, an error status or a missing layer line is an error (exit 1; the JSON still records what was seen).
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
import base64
import json
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from pathlib import Path

N_TOKENS = 48
TEXTS = (
    "Name three rivers in Europe and one fact about each.",
    "Write a two-sentence summary of how a bicycle works.",
    "List the planets of the solar system in order from the sun.",
)
LAYER_LINE = ("Dense layer: engaged", "Dense layer: not applicable")


def png_data_url(size: int = 64) -> str:
    """A small gradient PNG (no imaging library): the same bytes for every arm."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return (
            struct.pack(">I", len(data))
            + body
            + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    rows = b"".join(
        b"\x00"
        + bytes(
            v for x in range(size) for v in ((x * 255) // size, (y * 255) // size, 128)
        )
        for y in range(size)
    )
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def compare(a: dict, b: dict, lp_tol: float = 1e-3) -> tuple[bool, list[str]]:
    """(identical, lines): text equal for every request of both arms, logprobs within ``lp_tol`` at every position."""
    lines, ok = [], True
    lines.append(f"layers: A={a.get('layer')!r} B={b.get('layer')!r}")

    def requests(
        d: dict,
    ) -> set[
        str
    ]:  # the harness adds its own device keys beside the replies: only dict entries are replies
        return {k for k, v in d.get("replies", {}).items() if isinstance(v, dict)}

    for key in sorted(requests(a) | requests(b)):
        ra, rb = a.get("replies", {}).get(key), b.get("replies", {}).get(key)
        if ra is None or rb is None:
            ok = False
            lines.append(f"{key}: missing in {'A' if ra is None else 'B'}")
            continue
        if ra["text"] != rb["text"]:
            ok = False
            lines.append(
                f"{key}: TEXT DIFFERS\n  A: {ra['text'][:120]!r}\n  B: {rb['text'][:120]!r}"
            )
            continue
        worst = max(
            (abs(x - y) for x, y in zip(ra["logprobs"], rb["logprobs"], strict=False)),
            default=0.0,
        )
        if len(ra["logprobs"]) != len(rb["logprobs"]) or worst > lp_tol:
            ok = False
            lines.append(
                f"{key}: logprobs differ (n {len(ra['logprobs'])} / {len(rb['logprobs'])}, worst {worst:.2e})"
            )
        else:
            lines.append(
                f"{key}: identical ({ra['tokens']} tokens, worst logprob diff {worst:.1e})"
            )
    return ok, lines


def _chat(base: str, content, timeout: float = 600) -> dict:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": N_TOKENS,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 0,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read())
    choice = obj["choices"][0]
    text = (choice["message"].get("content") or "") + (
        choice["message"].get("reasoning_content") or ""
    )
    lp = [
        float(t["logprob"]) for t in (choice.get("logprobs") or {}).get("content", [])
    ]
    usage = obj.get("usage") or {}
    if not text.strip() or not lp or int(usage.get("completion_tokens", 0)) < 1:
        raise RuntimeError(
            f"incomplete reply: text {text[:60]!r}, {len(lp)} logprobs, usage {usage}"
        )
    return {
        "text": text,
        "tokens": int(usage["completion_tokens"]),
        "logprobs": lp,
        "finish": choice.get("finish_reason"),
    }


def run(model: str, tree: str, port: int, out: Path) -> int:
    env = dict(
        _hermetic.scrub()[0],
        PYTHONPATH=os.path.join(tree, "python"),
        YUNSHU_AUTH_DISABLED="1",
        YUNSHU_APC_DISK="0",
        YUNSHU_HOST="127.0.0.1",
    )
    log_path = out.with_suffix(".log")
    log = open(log_path, "w")  # noqa: SIM115
    proc = subprocess.Popen(
        [sys.executable, "-m", "yunshu_cli", "serve", "--model", model, "--port", str(port), "--no-console"],
        cwd=tree, env=_hermetic.server_env(declared=env), stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )  # fmt: skip
    base = f"http://127.0.0.1:{port}"
    result: dict = {"model": model, "tree": tree, "replies": {}}
    try:
        for _ in range(1800):
            try:
                urllib.request.urlopen(base + "/v1/models", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited rc={proc.returncode}") from None
                time.sleep(1)
        else:
            raise RuntimeError("server not ready")
        image = [
            {"type": "text", "text": "Describe this image in one sentence."},
            {"type": "image_url", "image_url": {"url": png_data_url()}},
        ]
        for i, text in enumerate(TEXTS):
            result["replies"][f"text{i}_alone"] = _chat(base, text)
        # beside each other: the three texts and the image prompt at once
        beside: dict[str, dict] = {}
        errors: list[str] = []

        def go(key: str, content) -> None:
            try:
                beside[key] = _chat(base, content)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{key}: {exc!r}")

        result["replies"]["image_alone"] = _chat(base, image)
        threads = [
            threading.Thread(target=go, args=(f"text{i}_beside", t))
            for i, t in enumerate(TEXTS)
        ] + [threading.Thread(target=go, args=("image_beside", image))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise RuntimeError("; ".join(errors))
        result["replies"].update(beside)
        for i in range(len(TEXTS)):  # solo == concurrent inside the arm
            if (
                result["replies"][f"text{i}_alone"]["text"]
                != beside[f"text{i}_beside"]["text"]
            ):
                raise RuntimeError(
                    f"text{i}: alone differs from beside others within one arm"
                )
        text = log_path.read_text()
        layer = next(
            (ln for ln in text.splitlines() if any(k in ln for k in LAYER_LINE)), None
        )
        if layer is None:
            raise RuntimeError(
                "no 'Dense layer: engaged / not applicable' line in the server log"
            )
        result["layer"] = layer.split("Dense layer:", 1)[1].strip()
        out.write_text(json.dumps(result, indent=1))
        return 0
    except Exception as exc:  # noqa: BLE001
        result["error"] = repr(exc)
        out.write_text(json.dumps(result, indent=1))
        print(f"vlm_dense_identity: {exc!r}", file=sys.stderr)
        return 1
    finally:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--tree")
    ap.add_argument("--out")
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--lp-tol", type=float, default=1e-3)
    a = ap.parse_args()
    if a.compare:
        x, y = (json.loads(Path(p).read_text()) for p in a.compare)
        for arm, d in (("A", x), ("B", y)):
            if d.get("error"):
                print(f"{arm} errored: {d['error']}")
                return 1
        ok, lines = compare(x, y, a.lp_tol)
        print("\n".join(lines))
        print("IDENTICAL" if ok else "FAIL")
        return 0 if ok else 1
    if not (a.model and a.tree and a.out):
        ap.error("model, --tree and --out are required")
    return run(a.model, a.tree, a.port, Path(a.out))


if __name__ == "__main__":
    sys.exit(main())
