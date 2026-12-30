# Upstream (derived): ahoybrotherbear/MiniCPM-o-5_5-MLX-4bit (Apache-2.0) live/voice_stream.py @ 02b4d0c8ede8: speech tokens to sound in one-second pieces, after OpenBMB's utils.py and llama.cpp-omni
"""Speech tokens to sound in one-second pieces, for MiniCPM-o 5.5 live talk.

Token to mel is Step-Audio-2's flow model from mlx-audio, run with caches: every
piece sees the voice sample and the last two seconds. Mel to sound is the causal
vocoder. Follows OpenBMB's utils.py and llama.cpp-omni.
"""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .causal_hift import HOP, VocoderStream

SILENCE = 4218  # Speech token for 40 ms of silence.
PIECE, LOOKAHEAD = 25, 3
HISTORY = 100  # Mel frames that stay visible besides the voice sample.


def _attend(layer, x, cache):
    """Relative-position attention of new frames on the cached and new ones."""
    attn, (b, n, _) = layer.self_attn, x.shape
    q, k, v = attn.forward_qkv(x, x, x)
    if cache is not None:
        k = mx.concatenate([cache[0], k], axis=2)
        v = mx.concatenate([cache[1], v], axis=2)
    total = k.shape[2]
    # Distances from total-1 (oldest key) down to -(n-1) (newest).
    p = attn.linear_pos(_distances(total - 1, -(n - 1), attn.h * attn.d_k))
    p = p.reshape(1, -1, attn.h, attn.d_k).transpose(0, 2, 1, 3)
    u, w = attn.pos_bias_u[None, :, None], attn.pos_bias_v[None, :, None]
    far = (q + w) @ p.swapaxes(-1, -2)
    index = (n - 1 - mx.arange(n))[:, None] + mx.arange(total)[None]
    far = mx.take_along_axis(
        far, mx.broadcast_to(index, (b, attn.h, n, total)), axis=-1
    )
    scores = ((q + u) @ k.swapaxes(-1, -2) + far) / math.sqrt(attn.d_k)
    out = (mx.softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(b, n, -1)
    return attn.linear_out(out), (k, v)


def _distances(first, last, size):
    place = mx.arange(first, last - 1, -1, dtype=mx.float32)[:, None]
    scale = mx.exp(
        mx.arange(0, size, 2, dtype=mx.float32) * -(math.log(10000.0) / size)
    )
    return mx.stack([mx.sin(place * scale), mx.cos(place * scale)], -1).reshape(
        1, -1, size
    )


def _trim(cache, prompt, history):
    """Keep the voice sample and the newest frames."""
    return [
        (
            pair
            if pair[0].shape[2] <= prompt + history
            else tuple(
                mx.concatenate([x[:, :, :prompt], x[:, :, -history:]], axis=2)
                for x in pair
            )
        )
        for pair in cache
    ]


class FlowStream:
    """Speech tokens to mel frames. Keeps attention and convolution history."""

    def __init__(self, flow, prompt, steps=10, seed=0, dtype=mx.float16):
        self.flow, self.steps, self.dtype = flow, steps, dtype
        self._prepare(dtype)
        self.solve = mx.compile(self._solve)
        speaker = prompt["embedding"]
        speaker = speaker / (mx.linalg.norm(speaker, axis=1, keepdims=True) + 1e-8)
        self.speaker = flow.spk_embed_affine_layer(speaker)
        mel = prompt["prompt_feat"]
        self.prompt = mel.shape[1]
        self.noise = mx.random.normal(
            (1, self.prompt + HISTORY + 2 * (PIECE + LOOKAHEAD), 80),
            key=mx.random.key(seed),
        ).astype(dtype)
        none = mx.zeros((2, 8, 0, 64), dtype), mx.zeros((2, 8, 0, 64), dtype)
        tail = mx.zeros((2, 2, 512), dtype)
        self.state = {
            "first": [None] * 6,  # Token-rate layers.
            "second": [None] * 4,  # Mel-rate layers.
            "ahead": None,
            "up": None,
            "steps": [[(none, tail, tail)] * 16 for _ in range(steps)],
        }
        tokens = prompt["prompt_token"][0].tolist()
        # The sample's own beginning stands in for the tokens after its end.
        self(tokens + tokens[:LOOKAHEAD], condition=mel)
        self.start = dict(self.state)

    def restart(self):
        self.state = dict(self.start)

    def _encode(self, tokens, final):
        encoder, state = self.flow.encoder, self.state
        x = self.flow.input_embedding(mx.array([tokens]))
        stage = encoder.embed
        x = stage.norm(stage.linear(x)) * stage.pos_enc.xscale
        # Each token is mixed with the three after it.
        ahead = encoder.pre_lookahead_layer
        if final:
            x = mx.pad(x, [(0, 0), (0, LOOKAHEAD), (0, 0)])
        y = nn.leaky_relu(ahead.conv1(x))
        x = x[:, :-LOOKAHEAD]
        before = state["ahead"]
        before = mx.zeros((1, 2, y.shape[-1])) if before is None else before
        y = mx.concatenate([before, y], axis=1)
        state["ahead"] = y[:, -2:]
        x = x + ahead.conv2(y)
        x, first = self._layers(encoder.encoders, x, state["first"])

        up = encoder.up_layer
        x = mx.repeat(x, up.stride, axis=1)
        before = state["up"]
        width = 2 * up.stride
        before = mx.zeros((1, width, x.shape[-1])) if before is None else before
        x = mx.concatenate([before, x], axis=1)
        state["up"] = x[:, -width:]
        x = up.conv(x)
        stage = encoder.up_embed
        x = stage.norm(stage.linear(x)) * stage.pos_enc.xscale
        x, second = self._layers(encoder.up_encoders, x, state["second"])
        state["first"] = _trim(first, self.prompt // 2, HISTORY // 2)
        state["second"] = _trim(second, self.prompt, HISTORY)
        return self.flow.encoder_proj(encoder.after_norm(x))

    @staticmethod
    def _layers(layers, x, cache):
        kept = []
        for layer, past in zip(layers, cache, strict=True):
            y, present = _attend(layer, layer.norm_mha(x), past)
            x = x + y
            x = x + layer.feed_forward(layer.norm_ff(x))
            kept.append(present)
        return x, kept

    def _prepare(self, dtype):
        """What depends only on the step, not on the sound, is worked out once."""
        net = self.flow.decoder.estimator
        net.apply(
            lambda w: w.astype(dtype) if mx.issubdtype(w.dtype, mx.floating) else w
        )
        self.times = [
            1 - math.cos(i / self.steps * math.pi / 2) for i in range(self.steps + 1)
        ]
        self.mods = []
        for time in self.times[:-1]:
            t = nn.silu(net.t_embedder(mx.array([time], dtype))[:, None])
            blocks = [
                mx.split(b.adaLN_modulation[1](t), 9, axis=-1) for b in net.blocks
            ]
            self.mods.append(
                (blocks, mx.split(net.final_layer.adaLN_modulation[1](t), 2, axis=-1))
            )
        mx.eval(self.mods)

    @staticmethod
    def _block(block, x, mod, past):
        """One transformer block of the flow model, on new frames only."""
        s1, g1, a1, s2, g2, a2, s3, g3, a3 = mod
        (k0, v0), tail1, tail2 = past

        attn, (b, n, _) = block.attn, x.shape
        y = block.norm1(x) * (1 + g1) + s1
        q = attn.q_norm(attn.to_heads(attn.to_q(y)))
        k = attn.k_norm(attn.to_heads(attn.to_k(y)))
        v = attn.to_heads(attn.to_v(y))
        k = mx.concatenate([k0, k], axis=2)
        v = mx.concatenate([v0, v], axis=2)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale)
        x = x + a1 * attn.proj(y.transpose(0, 2, 1, 3).reshape(b, n, -1))

        y, conv = block.norm3(x) * (1 + g3) + s3, block.conv.block
        y = mx.concatenate([tail1, y], axis=1)
        tail1 = y[:, -2:]
        y = mx.concatenate([tail2, nn.mish(conv[3](conv[1](y)))], axis=1)
        tail2 = y[:, -2:]
        x = x + a3 * conv[6](y)
        x = x + a2 * block.mlp(block.norm2(x) * (1 + g2) + s2)
        return x, ((k, v), tail1, tail2)

    def _solve(self, x, fixed, past):
        """From noise to mel, in a few steps; each step has its own history."""
        net, rate = self.flow.decoder.estimator, self.flow.decoder.inference_cfg_rate
        kept = []
        for i, (mods, (shift, scale)) in enumerate(self.mods):
            h = net.in_proj(mx.concatenate([mx.concatenate([x, x]), fixed], axis=-1))
            layers = []
            for block, mod, block_past in zip(net.blocks, mods, past[i], strict=True):
                h, (pair, *tails) = self._block(block, h, mod, block_past)
                layers.append((*_trim([pair], self.prompt, HISTORY), *tails))
            kept.append(layers)
            h = net.final_layer.linear(
                net.final_layer.norm_final(h) * (1 + scale) + shift
            )
            with_it, without = mx.split(h, 2)
            step = (1 + rate) * with_it - rate * without
            x = x + (self.times[i + 1] - self.times[i]) * step
        return x, kept

    def __call__(self, tokens, final=False, condition=None):
        """Returns [frames, 80]: two frames per token, the look-ahead not included."""
        mu = self._encode(tokens, final)
        frames = mu.shape[1]
        past = self.state["steps"]
        offset = past[0][0][0][0].shape[2]
        x = self.noise[:, offset : offset + frames]
        speaker = mx.broadcast_to(self.speaker[:, None], (1, frames, 80))
        condition = mx.zeros_like(mu) if condition is None else condition
        # With the conditions, and without them.
        fixed = mx.concatenate([mu, speaker, condition], axis=-1).astype(self.dtype)
        fixed = mx.concatenate([fixed, mx.zeros_like(fixed)])
        # Whole pieces have the same shapes every time; odd ones are not worth compiling.
        solve = self.solve if frames == 2 * PIECE else self._solve
        x, self.state["steps"] = solve(x, fixed, past)
        mx.eval(x, self.state)
        return x[0].astype(mx.float32)


class VoiceStream:
    """The model's voice in live talk. One call per second of speech tokens."""

    sample_rate = 24000

    def __init__(self, flow, vocoder, prompt, steps=10):
        self.flow = FlowStream(flow, prompt, steps)
        self.vocoder = vocoder
        self.restart()

    def restart(self):
        """Begin a new turn; also after a break, when the old one is dropped."""
        self.flow.restart()
        self.stream = VocoderStream(self.vocoder)
        # Silence in front, so that a short first piece is long enough to start.
        self.waiting = [SILENCE] * LOOKAHEAD
        self.floor = 2  # Frames at the very start that are made silent.
        self.samples = 0

    def __call__(self, tokens, final=False):
        """Sound for these tokens; at least one second, unless it is the last piece."""
        self.waiting += tokens
        first, parts = self.samples == 0, []
        least = 10 if first else PIECE + LOOKAHEAD
        while len(self.waiting) >= least:
            piece = self.waiting[: PIECE + LOOKAHEAD]
            parts.append(self._run(piece, False))
            self.waiting = self.waiting[len(piece) - LOOKAHEAD :]
        if final:
            if first and not parts:
                self.waiting += [SILENCE] * (8 - len(self.waiting))
            parts.append(self._run(self.waiting, True))
            self.restart()
        sound = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        if not final and len(sound) < self.sample_rate:
            sound = np.pad(sound, (self.sample_rate - len(sound), 0))
        return sound

    def _run(self, tokens, final):
        mel = self.flow(tokens, final) if tokens else mx.zeros((0, 80))
        floor = min(self.floor, mel.shape[0])
        if floor:
            low = mx.broadcast_to(mel.min(axis=0), (floor, 80))
            mel = mx.concatenate([low, mel[floor:]])
            self.floor -= floor
        sound = np.array(self.stream(mel, final))
        # The vocoder clicks where the silence meets the first word: dip there.
        center, half = 2 * LOOKAHEAD * HOP, 0.03 * self.sample_rate
        place = np.arange(self.samples, self.samples + len(sound))
        away = np.minimum(np.abs(place - center) / half, 1.0)
        self.samples += len(sound)
        return (sound * (0.5 - 0.5 * np.cos(np.pi * away))).astype(np.float32)
