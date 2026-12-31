"""Measure the pitch of every voice of a speech model and record it beside the maker's facts.

    python scripts/measure_voice_pitch.py <model folder>

Each voice says the preview sentence of its own language; the median fundamental frequency goes into
``python/yunshu_engine/data/voice_facts.json`` under ``measured_hz``. Runs the model: submit it through gpuq.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path

import mlx
import mlx_vlm
import numpy as np
import soundfile as sf

from yunshu_engine.tts_engine import TTSEngine
from yunshu_engine.voice_catalog import family_of, voices_of
from yunshu_engine.voice_pitch import median_pitch
from yunshu_gateway.routers.voice_preview import SENTENCES, sentence_language

FACTS = (
    Path(__file__).resolve().parents[1] / "python/yunshu_engine/data/voice_facts.json"
)


async def main(folder: str) -> None:
    family = family_of(folder)
    table = json.loads(FACTS.read_text(encoding="utf-8"))
    if family not in table:
        raise SystemExit(f"no facts table for {folder} (family {family})")
    print(
        f"mlx {mlx.core.__version__} mlx_vlm {mlx_vlm.__version__} family {family}",
        flush=True,
    )
    engine = TTSEngine(folder)
    await engine.start()
    measured: dict[str, int] = dict(table[family].get("measured_hz", {}))
    failed: dict[str, str] = {}
    for voice in voices_of(folder) or []:
        language = sentence_language((voice.get("languages") or ["en"])[0])
        try:
            sound = await engine.synthesize(SENTENCES[language], voice=voice["id"])
        except Exception as e:  # noqa: BLE001 - say which and go on
            failed[voice["id"]] = f"{type(e).__name__}: {e}"
            print("FAILED", voice["id"], failed[voice["id"]], flush=True)
            continue
        samples, rate = sf.read(io.BytesIO(bytes(sound)), dtype="float32")
        hz = median_pitch(np.asarray(samples), rate)
        if hz:
            measured[voice["id"]] = round(hz)
        print(voice["id"], language, f"{len(samples) / rate:.1f}s", hz, flush=True)
    await engine.stop()
    table[family]["measured_hz"] = measured
    FACTS.write_text(
        json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"measured {len(measured)} failed {len(failed)}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
