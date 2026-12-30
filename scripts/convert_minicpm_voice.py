"""Put MiniCPM-o 5.5's release voice assets beside its served checkpoint.

Run through gpuq (one model load: the codec). No checkpoint Python is executed;
PyTorch input is read with weights_only=True. Serving reads only safetensors.

    python scripts/convert_minicpm_voice.py RELEASE_VOICE_DIR CHECKPOINT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_config(
    checkpoint: Path,
    voices: dict[str, str],
    sources: dict[str, str],
    folder: str = "voice",
) -> None:
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["yunshu_speech"] = {
        "sample_rate": 24000,
        "flow": f"{folder}/flow.safetensors",
        "vocoder": f"{folder}/causal_hift.safetensors",
        "voices": voices,
        "reference_voices": {name: f"{folder}/{name}.wav" for name in voices},
        "source_sha256": sources,
    }
    part = path.with_suffix(".voice.tmp")
    part.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    part.replace(path)


def convert(source: Path, checkpoint: Path) -> None:
    # Use a fresh asset directory, then atomically publish its config. A failed
    # reconversion never replaces files referenced by an existing config.
    checkpoint = checkpoint.resolve()
    if not (checkpoint / "config.json").is_file():
        raise ValueError(f"checkpoint config is missing: {checkpoint}")
    with tempfile.TemporaryDirectory(prefix=".voice-", dir=checkpoint) as temporary:
        stage = Path(temporary)
        sources = _convert(source, stage)
        name = (
            "voice-"
            + hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[
                :16
            ]
        )
        folder = checkpoint / "voice" / name
        folder.parent.mkdir(exist_ok=True)
        if folder.exists():
            # The source bytes identify a completed immutable asset set.
            folder = folder.with_name(name + "-" + stage.name.removeprefix(".voice-"))
        stage.rename(folder)
        relative = folder.relative_to(checkpoint).as_posix()
        voices = {name: f"{relative}/{name}.safetensors" for name in ("zh", "en")}
        write_config(checkpoint, voices, sources, relative)


def _convert(source: Path, out: Path) -> dict[str, str]:
    import mlx.core as mx
    import numpy as np
    import onnxruntime as ort
    from mlx_audio.codec.models.s3 import log_mel_spectrogram
    from mlx_audio.codec.models.stepaudio2.convert import (
        load_torch_weights,
        sanitize_campplus_onnx_weights,
        sanitize_flow_weights,
    )
    from mlx_audio.codec.models.stepaudio2.flow import CausalMaskedDiffWithXvec
    from mlx_audio.codec.models.stepaudio2.speaker import StepAudio2CAMPPlus
    from mlx_audio.tts.models.chatterbox.s3gen.mel import mel_spectrogram
    from mlx_audio.utils import load_audio

    from yunshu_engine.arch.minicpm_o.causal_hift import CausalHiFT

    raw = source / "token2wav_causal_vocoder"
    required = [
        raw / name
        for name in (
            "flow.pt",
            "hift.pt",
            "campplus.onnx",
            "speech_tokenizer_v2_25hz.onnx",
        )
    ]
    references = {name: source / f"ref_audio_{name}.wav" for name in ("zh", "en")}
    for path in [*required, *references.values()]:
        if not path.is_file():
            raise ValueError(f"release voice asset is missing: {path}")
    flow = CausalMaskedDiffWithXvec()
    flow.load_weights(
        list(sanitize_flow_weights(flow, load_torch_weights(raw / "flow.pt")).items())
    )
    vocoder = CausalHiFT()
    vocoder.load_weights(
        list(vocoder.sanitize(load_torch_weights(raw / "hift.pt")).items())
    )
    speaker = StepAudio2CAMPPlus()
    speaker.load_weights(
        list(sanitize_campplus_onnx_weights(speaker, raw / "campplus.onnx").items())
    )
    for model in (flow, vocoder, speaker):
        model.eval()  # batch norm and dropout as at inference
    from mlx.utils import tree_flatten

    for name, model in (("flow", flow), ("causal_hift", vocoder)):
        weights = dict(tree_flatten(model.parameters()))
        mx.eval(weights)
        mx.save_safetensors(str(out / f"{name}.safetensors"), weights)
    # The release's tokenizer runs only during conversion, never in the server.
    session = ort.InferenceSession(
        str(raw / "speech_tokenizer_v2_25hz.onnx"), providers=["CPUExecutionProvider"]
    )
    for name, path in references.items():
        clip16 = load_audio(str(path), sample_rate=16000)
        clip24 = load_audio(str(path), sample_rate=24000)
        mel = log_mel_spectrogram(clip16)[None]
        inputs = session.get_inputs()
        lens_dtype = np.int64 if inputs[1].type == "tensor(int64)" else np.int32
        result = session.run(
            None,
            {
                inputs[0].name: np.asarray(mel, np.float32),
                inputs[1].name: np.array([mel.shape[-1]], lens_dtype),
            },
        )
        tokens = mx.array(result[0], mx.int32).reshape(1, -1)
        if len(result) > 1:
            tokens = tokens[:, : int(np.asarray(result[1]).reshape(-1)[0])]
        if not tokens.size:
            raise ValueError(f"reference voice {name} has no speech tokens")
        features = mel_spectrogram(clip24[None]).transpose(0, 2, 1)
        frames = tokens.shape[1] * flow.up_rate
        if features.shape[1] < frames:
            features = mx.concatenate(
                [
                    features,
                    mx.repeat(features[:, -1:], frames - features.shape[1], axis=1),
                ],
                axis=1,
            )
        prompt = {
            "prompt_token": tokens,
            "prompt_token_len": mx.array([tokens.shape[1]], mx.int32),
            "prompt_feat": features[:, :frames],
            "prompt_feat_len": mx.array([frames], mx.int32),
            "embedding": speaker.inference(clip16),
        }
        mx.eval(prompt)
        mx.save_safetensors(str(out / f"{name}.safetensors"), prompt)
        shutil.copyfile(path, out / f"{name}.wav")
    # Publish the config only after every asset is complete; a failed conversion
    # leaves the old refusal rather than exposing a half-converted voice.
    return {
        str(p.relative_to(source)): digest(p) for p in [*required, *references.values()]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    convert(args.source, args.checkpoint)


if __name__ == "__main__":
    main()
