"""SPEC-36: the transcription route over HTTP on a private server (no victim): language label, word timestamps, a bad language.

Each check prints one json line; any failed check makes the job exit nonzero. Usage (device job):
  python s36_http.py --out OUT.jsonl --work DIR --zh ZH.wav [--port 18995]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "python"))
import s28_ab  # noqa: E402

from yunshu_verify import paths as host  # noqa: E402

VENV_PY = str(HERE.parents[1] / ".venv/bin/python")
EN = host.BUILD_ROOT / "rsi/results/s34/clip-10s.wav"


def checks(models: list[str], zh: Path) -> list[tuple[str, str, dict, Path, dict]]:
    """(label, model, form fields, file, expectations) for every request."""
    out = []
    for m in models:
        out.append(
            (
                f"{m}: no language, word timestamps",
                m,
                {
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": "word",
                },
                EN,
                {"status": 200, "language": "en", "words": True},
            )
        )
        out.append(
            (
                f"{m}: language=en",
                m,
                {"language": "en", "response_format": "json"},
                EN,
                {"status": 200},
            )
        )
    for m in models:
        if m.startswith("cohere"):
            out.append(
                (f"{m}: language=sw", m, {"language": "sw"}, EN, {"status": 400})
            )
            out.append(
                (
                    f"{m}: language=zh-CN",
                    m,
                    {"language": "zh-CN", "response_format": "verbose_json"},
                    zh,
                    {"status": 200, "language": "zh"},
                )
            )
            out.append(
                (
                    f"{m}: no language on Chinese",
                    m,
                    {"response_format": "verbose_json"},
                    zh,
                    {"status": 200, "language": "zh"},
                )
            )
    return out


_NAMES = {"english": "en", "chinese": "zh"}


def _code(language) -> str:
    lang = str(language or "").strip().lower()
    return _NAMES.get(lang, lang[:2])


def judge(resp_status: int, body: dict, expect: dict) -> list[str]:
    """What is wrong with one response (empty = the check passed)."""
    bad = []
    if resp_status != expect["status"]:
        bad.append(f"status {resp_status} != {expect['status']}")
    if resp_status == 200:
        if "language" in expect and _code(body.get("language")) != expect["language"]:
            bad.append(f"language {body.get('language')!r} != {expect['language']!r}")
        if expect.get("words") and not (
            body.get("words") or any(s.get("words") for s in body.get("segments", []))
        ):
            bad.append("no words")
        if not str(body.get("text", "")).strip():
            bad.append("empty text")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--zh", required=True)
    ap.add_argument("--models", default="cohere-transcribe-2.0-nano,whisper-small-mlx")
    ap.add_argument("--port", type=int, default=18995)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    cases = checks(a.models.split(","), Path(a.zh))
    if a.dry:
        print({"cases": [c[0] for c in cases]})
        return 0
    import httpx

    s28_ab.PY = VENV_PY
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    tree = str(HERE.parents[1])
    url = f"http://127.0.0.1:{a.port}"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "YUNSHU_"))
    }
    env.update(
        PYTHONPATH=str(Path(tree) / "python"), HF_HUB_OFFLINE="1", NO_PROXY="127.0.0.1"
    )
    with (work / "server.log").open("wb") as lf:
        proc = subprocess.Popen(
            s28_ab.serve_cmd(a.port, ["YUNSHU_AUX_SLICE_MS=40"]),
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            cwd=tree,
        )
    failed = 0
    try:
        s28_ab.wait_ready(url, proc, 300)
        with httpx.Client(base_url=url, timeout=300) as c:
            for label, model, fields, path, expect in cases:
                with path.open("rb") as fh:
                    r = c.post(
                        "/v1/audio/transcriptions",
                        data={"model": model, **fields},
                        files={"file": (path.name, fh, "audio/wav")},
                    )
                try:
                    body = r.json()
                except Exception:
                    body = {}
                bad = judge(r.status_code, body, expect)
                failed += bool(bad)
                rec = {
                    "check": label,
                    "status": r.status_code,
                    "language": body.get("language"),
                    "text": str(body.get("text", ""))[:90],
                    "words": len(body.get("words") or []),
                    "bad": bad,
                }
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                with out.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return 1 if failed else 0
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            proc.wait(30)


if __name__ == "__main__":
    raise SystemExit(main())
