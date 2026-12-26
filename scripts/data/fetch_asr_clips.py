"""SPEC-36 data fetch (network + CPU only, no MLX): LibriSpeech test-clean (100 utterances + a >= 5 min concatenation)
and FLEURS cmn_hans_cn test (100 utterances), as 16 kHz mono WAV + refs.jsonl, through the Hugging Face datasets-server.

Usage: python fetch_asr_clips.py OUT_DIR
"""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf


def _get(url: str) -> bytes:
    for i in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"fetch failed: {url[:80]}")


def _rows(dataset: str, config: str, split: str, total: int) -> list[dict]:
    out: list[dict] = []
    while len(out) < total:
        n = min(100, total - len(out))
        url = (
            "https://datasets-server.huggingface.co/rows?dataset="
            + dataset
            + "&config="
            + config
            + "&split="
            + split
            + f"&offset={len(out)}&length={n}"
        )
        out += [r["row"] for r in json.loads(_get(url))["rows"]]
    return out


def _wav16(row: dict) -> np.ndarray:
    data, sr = sf.read(io.BytesIO(_get(row["audio"][0]["src"])), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import scipy.signal as ss

        data = ss.resample_poly(data, 16000, sr).astype("float32")
    return data


def libri(out: Path) -> None:
    lib = _rows("openslr/librispeech_asr", "clean", "test", 400)
    refs = []
    for i, r in enumerate(lib[:100]):
        wav = _wav16(r)
        p = out / "libri" / f"{i:03d}.wav"
        p.parent.mkdir(exist_ok=True)
        sf.write(p, wav, 16000, subtype="PCM_16")
        refs.append({"file": str(p), "ref": r["text"], "sec": len(wav) / 16000})
    (out / "libri.jsonl").write_text("\n".join(json.dumps(x) for x in refs) + "\n")
    # long clip: consecutive utterances joined by 0.3 s silence, >= 330 s
    parts, texts, total = [], [], 0.0
    for r in lib[100:]:
        wav = _wav16(r)
        parts += [wav, np.zeros(4800, dtype="float32")]
        texts.append(r["text"])
        total += len(wav) / 16000 + 0.3
        if total >= 330:
            break
    sf.write(out / "long.wav", np.concatenate(parts), 16000, subtype="PCM_16")
    (out / "long.json").write_text(json.dumps({"ref": " ".join(texts), "sec": total}))


def zh(out: Path) -> None:
    base = "https://huggingface.co/datasets/FluidInference/fleurs-full/resolve/main/cmn_hans_cn/"
    trans = _get(base + "cmn_hans_cn.trans.txt").decode().splitlines()[:100]
    refs = []
    for i, line in enumerate(trans):
        name, _, text = line.partition(" ")
        data, sr = sf.read(io.BytesIO(_get(base + name + ".wav")), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        p = out / "zh" / f"{i:03d}.wav"
        p.parent.mkdir(exist_ok=True)
        sf.write(p, data, sr, subtype="PCM_16")
        refs.append(
            {"file": str(p), "ref": text.replace(" ", ""), "sec": len(data) / sr}
        )
    (out / "zh.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in refs) + "\n"
    )


def ted(out: Path, count: int = 3) -> None:
    """The ``count`` shortest whole talks of TED-LIUM long form (one speaker, one take, their own pauses): the
    recordings the joined clips above do not stand for."""
    import pyarrow.parquet as pq

    name = "data/test-00000-of-00001-7a1bb92f62e929b8.parquet"
    local = out / "tedlium-test.parquet"
    if not local.exists():
        local.write_bytes(
            _get(
                "https://huggingface.co/datasets/distil-whisper/tedlium-long-form/resolve/main/"
                + name
            )
        )
    rows = pq.read_table(local).to_pylist()
    talks = []
    for row in rows:
        data, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != 16000:
            import scipy.signal as ss

            data = ss.resample_poly(data, 16000, sr).astype("float32")
        talks.append((len(data) / 16000, row["text"], data))
    refs = []
    for i, (sec, text, data) in enumerate(sorted(talks, key=lambda t: t[0])[:count]):
        p = out / "ted" / f"{i}.wav"
        p.parent.mkdir(exist_ok=True)
        sf.write(p, data, 16000, subtype="PCM_16")
        refs.append({"file": str(p), "ref": text, "sec": sec})
    (out / "ted.jsonl").write_text("\n".join(json.dumps(x) for x in refs) + "\n")


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "long.json").exists():
        libri(out)
    if not (out / "zh.jsonl").exists():
        zh(out)
    ted(out)
    print("done")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
