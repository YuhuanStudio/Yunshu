"""The per-modality workspace estimates are measured tables read by step-up, never interpolated or invented."""

from __future__ import annotations

import struct
import wave

from yunshu_engine import workspace_estimates as we
from yunshu_engine.asr_engine import ASREngine
from yunshu_engine.image_engine import ImageGenEngine
from yunshu_engine.scoring_engine import TextScoringEngine
from yunshu_engine.tts_engine import TTSEngine
from yunshu_engine.vl_embedding_engine import VLEmbeddingEngine

GIB = 1 << 30


def _all_tables():
    yield "image", we.IMAGE_UNTILED
    yield "embed", we.EMBED
    yield "rerank", we.RERANK
    yield from {**we.TTS, **we.ASR}.items()


def test_every_table_is_ascending_in_size_and_never_decreases():
    """Sizes strictly ascend; a measurement that dipped (Qwen3-TTS 720 chars after 360) is stored as the running maximum, so
    a bigger request is never estimated below a smaller measured one."""
    for name, pts in _all_tables():
        keys = [k for k, _ in pts]
        vals = [v for _, v in pts]
        assert keys == sorted(set(keys)), name
        assert vals == sorted(vals), name


def test_step_up_takes_the_next_measured_point_and_saturates_above_the_range():
    pts = ((10, 1.0), (20, 2.0))
    assert we.step_up(pts, 1) == GIB
    assert we.step_up(pts, 10) == GIB
    assert (
        we.step_up(pts, 11) == 2 * GIB
    )  # between two points: the larger, never an interpolation
    assert we.step_up(pts, 999) == 2 * GIB


def test_image_workspace_is_a_function_of_the_pixel_count_with_the_one_megapixel_cliff():
    """Z-Image-Turbo (b43-ws2-image): 512^2 5.06, 768^2 7.48, 1024^2 13.30 untiled; tiled above 1 MP at 5.06 GiB. The
    1024^2 request reserves MORE than the 1536^2 one: the decode is tiled by the pixel count alone."""
    assert we.image_bytes(512, 512) == int(5.055 * GIB)
    assert we.image_bytes(1024, 1024) == int(13.298 * GIB)
    assert we.image_bytes(1280, 1280) == we.image_bytes(2048, 2048) == int(5.059 * GIB)
    assert we.image_bytes(1024, 1024) > we.image_bytes(1536, 1536)
    assert we.image_bytes(1024, 1025) == int(5.059 * GIB)  # just above 1 MP: tiled
    assert we.image_bytes(600, 900) == we.image_bytes(
        768, 768
    )  # 0.61 MP steps up to the 768^2 point
    assert we.image_bytes(64, 64) == int(
        5.055 * GIB
    )  # below the smallest measurement: its floor


def test_the_image_engine_estimates_text_to_image_only():
    eng = ImageGenEngine.__new__(ImageGenEngine)
    assert eng.workspace_bytes(
        "generate_image", {"width": 1024, "height": 1024}
    ) == int(13.298 * GIB)
    assert eng.workspace_bytes("generate_image", {}) == int(
        13.298 * GIB
    )  # the defaults are 1024 x 1024
    assert (
        eng.workspace_bytes("generate", {"width": 512, "height": 512, "image": b"x"})
        == 0
    )
    assert (
        eng.workspace_bytes("inpaint", {"width": 512, "height": 512}) == 0
    )  # not measured
    assert eng.workspace_bytes("generate_controlled_image", {}) == 0


class _Model:
    pass


def _model_of(module: str):
    cls = type("M", (), {"__module__": module})
    return cls()


def test_tts_estimate_follows_the_model_family_and_the_text_length():
    eng = TTSEngine.__new__(TTSEngine)
    eng._model = _model_of("mlx_audio.tts.models.kokoro.kokoro")
    assert eng.workspace_bytes("synthesize", {"text": "x" * 45}) == int(0.839 * GIB)
    assert eng.workspace_bytes("synthesize", {"text": "x" * 100000}) == int(2.796 * GIB)
    eng._model = _model_of("mlx_audio.tts.models.qwen3_tts.qwen3_tts")
    assert eng.workspace_bytes("synthesize", {"text": "x" * 300}) == int(6.048 * GIB)
    eng._model = _model_of(
        "mlx_audio.tts.models.dia.dia"
    )  # no measurement: no estimate
    assert eng.workspace_bytes("synthesize", {"text": "hello"}) == 0


def _wav(path, seconds):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack("<h", 0) * int(16000 * seconds))


def test_asr_estimate_reads_the_wav_length_and_follows_the_family(tmp_path):
    p = tmp_path / "a.wav"
    _wav(p, 100)
    eng = ASREngine.__new__(ASREngine)
    eng._model = _model_of("mlx_audio.stt.models.qwen3_asr.qwen3_asr")
    assert eng.workspace_bytes("transcribe", {"audio_path": str(p)}) == int(2.016 * GIB)
    eng._model = _model_of("mlx_audio.stt.models.whisper.whisper")
    assert eng.workspace_bytes("transcribe", {"audio_path": str(p)}) == int(0.938 * GIB)
    (tmp_path / "a.mp3").write_bytes(b"ID3")
    assert (
        eng.workspace_bytes("transcribe", {"audio_path": str(tmp_path / "a.mp3")}) == 0
    )  # length not in a WAV header
    eng._model = _model_of("mlx_audio.stt.models.parakeet.parakeet")
    assert eng.workspace_bytes("transcribe", {"audio_path": str(p)}) == 0


def test_embedding_estimate_counts_text_words_and_refuses_to_guess_for_images():
    eng = VLEmbeddingEngine.__new__(VLEmbeddingEngine)
    assert eng.workspace_bytes("embed", {"inputs": ["one two three"]}) == int(
        0.227 * GIB
    )
    assert eng.workspace_bytes("embed", {"inputs": ["w " * 300]}) == int(0.773 * GIB)
    assert eng.workspace_bytes("embed", {"inputs": [{"text": "a", "image": b"x"}]}) == 0
    assert eng.workspace_bytes("rerank", {"documents": ["a"]}) == 0


def test_scoring_estimate_is_the_longest_pair_not_the_sum():
    eng = TextScoringEngine.__new__(TextScoringEngine)
    pairs = [
        ("q " * 3, "d " * 100)
    ] * 50  # 50 pairs, each 103 words: one forward at a time
    assert eng.workspace_bytes("score_pairs", {"pairs": pairs}) == int(0.288 * GIB)
    assert eng.workspace_bytes("classify", {"texts": ["a"]}) == 0


def test_cohere_transcribe_family_has_a_measured_working_set():
    from yunshu_engine import workspace_estimates as we

    class Model:
        __module__ = "mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2"

    assert we.family_of(Model(), we.ASR) == "cohere_asr_v2"
    assert we.step_up(we.ASR["cohere_asr_v2"], 6) == int(0.035 * we.GIB)
    assert we.step_up(we.ASR["cohere_asr_v2"], 3600) == int(0.236 * we.GIB)
