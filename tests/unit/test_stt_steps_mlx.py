"""SPEC-36: the stepped generators against the upstream computation on small random models (MLX): Whisper's encoder and token loop, Qwen3-ASR's audio tower, Cohere Transcribe 2's window loop."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine import stt_steps


def test_whisper_rewrites_apply_to_the_installed_source():
    from yunshu_engine import whisper_steps

    assert whisper_steps.available()
    built = whisper_steps._build()
    assert built["generate"].__name__ == "generate_steps"
    assert built["task"].__name__ == "SteppedDecodingTask"
    import inspect

    assert inspect.isgeneratorfunction(built["generate"])
    assert inspect.isgeneratorfunction(built["task"].run_steps)
    assert inspect.isgeneratorfunction(built["task"]._main_loop_steps)


def test_whisper_encoder_steps_equal_the_upstream_encoder():
    import mlx.core as mx
    from mlx_audio.stt.models.whisper.whisper import AudioEncoder

    from yunshu_engine.whisper_steps import encoder_steps

    mx.random.seed(3)
    enc = AudioEncoder(4, 8, 16, 2, 3, mx.float32)
    x = mx.random.normal((1, 16, 4))
    want = enc(x)
    gen = encoder_steps(enc, x, stt_steps.Pacer(0.0))  # a yield after every block
    yields = 0
    while True:
        try:
            next(gen)
            yields += 1
        except StopIteration as stop:
            got = stop.value
            break
    assert yields == 3
    assert mx.array_equal(want, got)


def test_whisper_main_loop_steps_return_what_upstream_returns():
    import mlx.core as mx
    from mlx_audio.stt.models.whisper import decoding as dec

    from yunshu_engine import whisper_steps

    eot, vocab = 9, 10

    class Inf:
        def logits(self, inputs, audio_features):
            last = np.array(inputs)[:, -1]
            out = np.full((inputs.shape[0], inputs.shape[1], vocab), -5.0, np.float32)
            for b, t in enumerate(last):
                # token t -> t + 1, so the run walks 1, 2, ... up to eot
                out[b, -1, min(int(t) + 1, eot)] = 5.0
            return mx.array(out)

    def fake():
        return SimpleNamespace(
            inference=Inf(),
            decoder=dec.GreedyDecoder(0.0, eot),
            logit_filters=[],
            tokenizer=SimpleNamespace(no_speech=None),
            sot_index=0,
            sample_len=20,
            n_ctx=64,
        )

    tokens = mx.array([[0]])
    want = dec.DecodingTask._main_loop(fake(), None, tokens)
    task = fake()
    task._pacer = stt_steps.Pacer(0.0)
    gen = whisper_steps._build()["task"]._main_loop_steps(task, None, tokens)
    yields = 0
    while True:
        try:
            next(gen)
            yields += 1
        except StopIteration as stop:
            got = stop.value
            break
    assert yields >= 5
    assert np.array_equal(np.array(want[0]), np.array(got[0]))
    assert np.array_equal(np.array(want[1]), np.array(got[1]))
    assert np.array(got[0])[0, -1] == eot


def _fake_cohere(vocab_text="hello world"):
    import mlx.core as mx

    langs = (
        "ar",
        "de",
        "el",
        "en",
        "es",
        "fr",
        "it",
        "ja",
        "ko",
        "nl",
        "pl",
        "pt",
        "vi",
        "zh",
    )
    tok_ids = {f"<|{c}|>": 100 + i for i, c in enumerate(langs)}
    words = vocab_text.split()

    class Tok:
        def token_to_id(self, t):
            return tok_ids.get(t)

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(words[i] for i in ids)

    class Layer:
        def __call__(self, x, valid):
            return x + 1.0

    class Enc:
        layers = [Layer(), Layer(), Layer()]

        def out_norm(self, x):
            return x

    enc = Enc()

    class Sub:
        layers = [SimpleNamespace(weight=mx.zeros((1,)))]

        def __call__(self, f, lengths):
            return f, lengths

    enc.subsampler = Sub()

    class Model:
        sample_rate = 16000
        config = SimpleNamespace(
            word_timestamp_layer=None,
            word_boundary_layer=None,
            decoder_config={"max_position_embeddings": 64},
            eos_token_id=3,
        )
        _tokenizer = Tok()
        model = {"encoder": enc, "decoder": SimpleNamespace(proj=lambda x: x)}

        def __init__(self):
            self.detect_prompts = []

        def prompt_tokens(self, language="en", transcript_mode="verbatim"):
            from yunshu_engine.cohere_steps import normalize_language

            assert normalize_language(language) == language
            return [13764, 7, 4, 5, 6, 21 if language == "auto" else 100]

        def _frontend(self, chunks):
            n = len(chunks[0]) // 160
            return mx.zeros((1, n, 4)), mx.array([n])

        def make_cache(self):
            return [{"n": 0}]

        def decode(self, ids, memory, valid, cache):
            if (
                ids.shape[1] > 1
                and "n" in cache[0]
                and cache[0]["n"] == 0
                and ids.shape[1] == 5
            ):
                # the language-slot probe (prompt without its language token): English wins
                out = np.zeros((1, ids.shape[1], 200), np.float32)
                out[0, -1, 103] = 9.0
                return mx.array(out)
            step = cache[0]["n"]
            cache[0]["n"] += 1
            out = np.zeros((1, ids.shape[1], 200), np.float32)
            out[0, -1, step if step < len(words) else 3] = 9.0
            return mx.array(out)

    return Model()


def _drive(gen):
    n = 0
    while True:
        try:
            next(gen)
            n += 1
        except StopIteration as stop:
            return n, stop.value


def test_cohere_steps_yield_between_stages_and_return_the_transcript(monkeypatch):
    pytest.importorskip("mlx_audio.stt.models.cohere_asr_v2.alignment")
    import mlx.core as mx

    from yunshu_engine import cohere_steps

    monkeypatch.setattr(
        "mlx_audio.stt.utils.load_audio",
        lambda p, sr=16000: mx.zeros((16000 * 3,)),
    )
    model = _fake_cohere()
    n, out = _drive(
        cohere_steps.cohere_v2_steps(model, "x.wav", slice_s=0.0, language="en")
    )
    assert out.text == "hello world"
    assert out.language == "en"
    assert out.segments[0]["start"] == 0.0 and out.segments[0]["end"] == 3.0
    # audio, features, three encoder layers, memory, two decoded tokens, the window end
    assert n >= 8


def test_cohere_auto_language_is_detected_from_the_language_slot(monkeypatch):
    pytest.importorskip("mlx_audio.stt.models.cohere_asr_v2.alignment")
    import mlx.core as mx

    from yunshu_engine import cohere_steps

    monkeypatch.setattr(
        "mlx_audio.stt.utils.load_audio",
        lambda p, sr=16000: mx.zeros((16000 * 3,)),
    )
    _, out = _drive(cohere_steps.cohere_v2_steps(_fake_cohere(), "x.wav", slice_s=0.0))
    assert out.language == "en"  # not "auto"
    assert out.text == "hello world"


def test_cohere_unsupported_language_raises_before_any_device_work(monkeypatch):
    pytest.importorskip("mlx_audio.stt.models.cohere_asr_v2.alignment")
    from yunshu_engine import cohere_steps

    with pytest.raises(ValueError, match="not supported"):
        next(
            cohere_steps.cohere_v2_steps(
                _fake_cohere(), "x.wav", slice_s=0.0, language="sw"
            )
        )


def test_qwen3_audio_encoder_steps_equal_the_upstream_encoder():
    import mlx.core as mx
    from mlx_audio.stt.models.qwen3_asr.config import AudioEncoderConfig
    from mlx_audio.stt.models.qwen3_asr.qwen3_asr import AudioEncoder

    from yunshu_engine import asr_steps

    fn = asr_steps._encoder_steps_fn()
    assert fn is not None
    cfg = AudioEncoderConfig(
        num_mel_bins=16,
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=32,
        d_model=16,
        n_window=4,
        n_window_infer=16,
        output_dim=8,
        downsample_hidden_size=8,
    )
    mx.random.seed(1)
    enc = AudioEncoder(cfg)
    x = mx.random.normal((1, 16, 40))
    want = enc(x, None)
    gen = fn(enc, stt_steps.Pacer(0.0), x, None)
    yields = 0
    while True:
        try:
            next(gen)
            yields += 1
        except StopIteration as stop:
            got = stop.value
            break
    assert yields == 3  # after the conv stage and after each of the two layers
    assert mx.array_equal(want, got)


def test_whisper_fallback_sampling_uses_the_calls_own_key_not_the_global_state():
    from yunshu_engine import whisper_steps

    decoder_cls = whisper_steps._build()["decoder"]
    mx.random.seed(1)
    logits = mx.random.normal((1, 50)) * 0.1  # flat: the sample depends on the key
    tokens = mx.array([[1, 2, 3]])

    def draw(seed, global_seed, steps=12):
        d = decoder_cls(0.8, 49)
        d.key = whisper_steps.Rng(seed).key()
        out = []
        toks, lp = tokens, mx.zeros(1)
        for _ in range(steps):
            mx.random.seed(
                global_seed
            )  # other engines on the thread may do anything to the global state
            toks, _, lp = d.update(toks, logits, lp)
            out.append(int(toks[0, -1].item()))
        return out

    a = draw(0, 111)
    assert a == draw(0, 222) == draw(0, 111)  # the global seed does not matter
    assert a != draw(7, 111)  # the request seed does
    assert len(set(a)) > 1  # and it really samples


def test_rng_key_is_a_pure_function_of_seed_and_attempt_number():
    from yunshu_engine import whisper_steps

    r1, r2 = whisper_steps.Rng(5), whisper_steps.Rng(5)
    k1 = [r1.key(), r1.key()]
    k2 = [r2.key(), r2.key()]
    assert all(mx.array_equal(a, b) for a, b in zip(k1, k2, strict=True))
    assert not mx.array_equal(k1[0], k1[1])


def test_whisper_family_runs_when_slicing_is_off_too():
    from yunshu_engine import whisper_steps

    assert whisper_steps.FAMILY.always is True
