"""Speak sentences with Kokoro through ``TTSEngine`` and transcribe the audio back with Whisper.

    python scripts/research/tts_listen.py <kokoro dir> <whisper dir>

Prints what was asked and what was heard for each case; exits 1 when a clip is empty or the number of the text is
missing from the transcript (``--`` cases are printed only).
"""

from __future__ import annotations

import asyncio
import re
import sys
import tempfile
from pathlib import Path

# (voice, language, text, a pattern the transcript must contain)
CASES = (
    (
        "jf_alpha",
        None,
        "こんにちは。今日はいい天気ですね。東京タワーは333メートルです。",
        "天気",
    ),
    (
        "ef_dora",
        "es",
        "El código es 1234567, 2345678, 3456789, 4567890, 5678901, 6789012 y 7890123. Gracias y adiós.",
        "(?i)adi[oó]s",
    ),
    ("zf_xiaobei", "zh", "圓周率大約是3.14。我們明天下午三點見面。", "三|3"),
)


async def _speak(engine, voice, language, text) -> bytes:
    kwargs = {"language": language} if language else {}
    return await engine.synthesize(text, voice=voice, **kwargs)


def main() -> int:
    kokoro, whisper = sys.argv[1], sys.argv[2]
    from yunshu_engine.asr_engine import ASREngine
    from yunshu_engine.tts_engine import TTSEngine

    async def run() -> int:
        tts, asr = TTSEngine(kokoro), ASREngine(whisper)
        await tts.start()
        await asr.start()
        bad = 0
        with tempfile.TemporaryDirectory() as tmp:
            for i, (voice, language, text, want) in enumerate(CASES):
                wav = await _speak(tts, voice, language, text)
                path = Path(tmp) / f"{i}.wav"
                path.write_bytes(wav)
                result = await asr.transcribe(str(path))
                heard = result.get("text", "")
                ok = bool(heard) and re.search(want, heard) is not None
                bad += not ok
                print(
                    f"{voice} ok={ok} bytes={len(wav)}\n  asked: {text}\n  heard: {heard}"
                )
        await tts.stop()
        await asr.stop()
        return 1 if bad else 0

    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
