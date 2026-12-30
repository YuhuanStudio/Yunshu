# Upstream (derived): ahoybrotherbear/MiniCPM-o-5_5-MLX-4bit (Apache-2.0) live/causal_hift.py @ 02b4d0c8ede8: the causal vocoder, itself after OpenBMB's utils.py and llama.cpp-omni
"""The causal vocoder of MiniCPM-o 5.5: mel frames in, sound out, piece by piece without seams.

A port of OpenBMB's CausalHiFTGenerator with the bounded streaming of its
llama.cpp-omni. Arrays are [batch, time, channels].
"""

import math

import mlx.core as mx
import mlx.nn as nn
from mlx_audio.tts.models.chatterbox.s3gen.hifigan import (
    hann_window_periodic,
    istft,
    stft,
)

HOP = 480  # Samples per mel frame.
F0_LEFT, F0_RIGHT = 8, 3  # Frames that the pitch needs around each frame.
LEFT, RIGHT = 31, 5  # The same for the decoder.
HARMONICS = 9


class CausalConv(nn.Conv1d):
    def __init__(self, inputs, outputs, kernel, stride=1, dilation=1, left=None):
        super().__init__(inputs, outputs, kernel, stride=stride, dilation=dilation)
        self.left = (kernel - 1) * dilation if left is None else left

    def __call__(self, x, right=0):
        return super().__call__(mx.pad(x, [(0, 0), (self.left, right), (0, 0)]))


class Snake(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = mx.ones(channels)

    def __call__(self, x):
        return x + mx.square(mx.sin(x * self.alpha)) / self.alpha


class ResBlock(nn.Module):
    def __init__(self, channels, kernel):
        super().__init__()
        dilations = (1, 3, 5)
        self.convs1 = [
            CausalConv(channels, channels, kernel, dilation=d) for d in dilations
        ]
        self.convs2 = [CausalConv(channels, channels, kernel) for _ in dilations]
        self.activations1 = [Snake(channels) for _ in dilations]
        self.activations2 = [Snake(channels) for _ in dilations]

    def __call__(self, x):
        for first, second, snake1, snake2 in zip(
            self.convs1, self.convs2, self.activations1, self.activations2, strict=True
        ):
            x = x + second(snake2(first(snake1(x))))
        return x


class PitchPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        # Activations sit between the convolutions in the checkpoint's numbering.
        self.condnet = [
            (
                None
                if i % 2
                else CausalConv(
                    512 if i else 80, 512, 3 if i else 4, left=2 if i else 0
                )
            )
            for i in range(9)
        ]
        self.classifier = nn.Linear(512, 1)

    def __call__(self, mel, final):
        x = mel
        for i in range(0, 9, 2):
            x = nn.elu(self.condnet[i](x, F0_RIGHT if final and i == 0 else 0))
        return mx.abs(self.classifier(x))[..., 0]


class CausalHiFT(nn.Module):
    sample_rate = 24000

    def __init__(self):
        super().__init__()
        rates, kernels = (8, 5, 3), (16, 11, 7)
        channels = [512, 256, 128, 64]
        self.rates = rates
        self.conv_pre = CausalConv(80, 512, 5, left=0)
        self.ups = [
            CausalConv(channels[i], channels[i + 1], kernels[i]) for i in range(3)
        ]
        strides = (15, 3, 1)
        self.source_downs = [
            CausalConv(18, channels[i + 1], 2 * s if s > 1 else 1, stride=s, left=s - 1)
            for i, s in enumerate(strides)
        ]
        self.source_resblocks = [
            ResBlock(channels[i + 1], kernel) for i, kernel in enumerate((7, 7, 11))
        ]
        self.resblocks = [
            ResBlock(channels[i + 1], kernel) for i in range(3) for kernel in (3, 7, 11)
        ]
        self.conv_post = CausalConv(64, 18, 7)
        self.f0_predictor = PitchPredictor()
        self.m_source = {"l_linear": nn.Linear(HARMONICS, 1)}
        self._window = hann_window_periodic(16)

    @staticmethod
    def sanitize(weights):
        """From the PyTorch names and layout; weight norm is multiplied out."""
        mark, result = ".parametrizations.weight.original", {}
        for key, value in weights.items():
            if key.endswith(mark + "1"):
                continue
            if key.endswith(mark + "0"):
                key = key[: -len(mark + "0")]
                v = weights[key + mark + "1"]
                norm = mx.sqrt(mx.sum(mx.square(v), axis=(1, 2), keepdims=True))
                key, value = key + ".weight", v * (value / norm)
            if value.ndim == 3:
                value = value.transpose(0, 2, 1)
            result[key] = value
        return result

    def source(self, f0, phase, noise):
        """The buzz and hiss that the filter shapes; phase runs on between pieces."""
        steps = f0[:, None] * mx.arange(1, HARMONICS + 1) / self.sample_rate
        cycles = mx.cumsum(steps - mx.floor(steps), axis=0) * HOP + phase
        cycles = cycles - mx.floor(cycles)
        voiced = (f0 > 10.0).astype(mx.float32)[:, None]
        tone = mx.repeat(0.1 * mx.sin(2 * math.pi * cycles) * voiced, HOP, axis=0)
        hiss = mx.repeat(voiced * 0.003 + (1 - voiced) * 0.1 / 3, HOP, axis=0)
        wave = mx.tanh(self.m_source["l_linear"](tone + noise * hiss))
        return wave[:, 0], cycles[-1]

    def decode(self, mel, source, final):
        """Sound for these frames; without final, the last RIGHT frames are held back."""
        spectrum = mx.concatenate(stft(source[None], 16, 4, self._window), axis=1)
        spectrum = spectrum.transpose(0, 2, 1)
        if not final:
            spectrum = spectrum[:, : -(RIGHT - 1) * HOP // 4]
        x = self.conv_pre(mel[None], RIGHT - 1 if final else 0)
        for i, rate in enumerate(self.rates):
            x = self.ups[i](mx.repeat(nn.leaky_relu(x, 0.1), rate, axis=1))
            if i == 2:
                x = mx.concatenate([x[:, 1:2], x], axis=1)
            x = x + self.source_resblocks[i](self.source_downs[i](spectrum))
            x = sum(block(x) for block in self.resblocks[3 * i : 3 * i + 3]) / 3
        x = self.conv_post(nn.leaky_relu(x, 0.01)).transpose(0, 2, 1)
        wave = istft(mx.exp(x[:, :9]), mx.sin(x[:, 9:]), 16, 4, self._window)[0]
        return mx.clip(wave if final else wave[:-HOP], -0.99, 0.99)


class VocoderStream:
    """One spoken turn. Keeps the few frames that the next piece still needs."""

    def __init__(self, vocoder: CausalHiFT, seed: int = 42):
        self.vocoder = vocoder
        self.key = mx.random.key(seed)
        self.mel, self.mel_start = mx.zeros((0, 80)), 0
        self.wave, self.wave_start = mx.zeros((0,)), 0  # Source signal.
        self.phase = mx.zeros((HARMONICS,))
        self.source_end = self.emitted = 0

    def __call__(self, mel, final=False):
        """mel: [new frames, 80]. Returns samples; RIGHT + F0_RIGHT frames lag behind."""
        self.mel = mx.concatenate([self.mel, mel])
        received = self.mel_start + self.mel.shape[0]
        source_end = max(self.source_end, received - (0 if final else F0_RIGHT))
        if source_end > self.source_end:
            start = max(0, self.source_end - F0_LEFT)
            f0 = self.vocoder.f0_predictor(
                self.mel[None, start - self.mel_start :], final
            )
            f0 = f0[0, self.source_end - start :]
            self.key, key = mx.random.split(self.key)
            noise = mx.random.uniform(shape=(f0.shape[0] * HOP, HARMONICS), key=key)
            wave, self.phase = self.vocoder.source(f0, self.phase, noise)
            self.wave = mx.concatenate([self.wave, wave])
            self.source_end = source_end

        end = max(self.emitted, source_end - (0 if final else RIGHT))
        sound = mx.zeros((0,))
        if end > self.emitted:
            start = max(0, self.emitted - LEFT)
            sound = self.vocoder.decode(
                self.mel[start - self.mel_start : source_end - self.mel_start],
                self.wave[(start - self.wave_start) * HOP :],
                final,
            )[(self.emitted - start) * HOP :]
            self.emitted = end

        keep = max(0, min(end - LEFT, source_end - F0_LEFT))
        self.mel, self.mel_start = self.mel[keep - self.mel_start :], keep
        keep = max(0, end - LEFT)
        self.wave = self.wave[(keep - self.wave_start) * HOP :]
        self.wave_start = keep
        mx.eval(sound, self.mel, self.wave, self.phase)
        return sound
