"""H3 request driver (SPEC-41): ``steps`` counts DiT evaluations (a schedule has one more point, the terminal 0), the
plan's runs tile the packed sequence, the MLX Euler update equals the numpy reference one, and latents survive the
rows <-> tensor round trip. Tiny shapes, no weights."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine.h3 import layout, pipeline


def _req(steps=6):
    return pipeline.Request(256, 160, 22, steps, 7)


def test_steps_are_evaluations():
    for steps in (1, 4, 6, 20, 50):
        pl = pipeline.plan(_req(steps), n_text=12)
        assert pl.steps == steps and len(pl.sigmas_video) == steps + 1
        assert (
            pl.sigmas_video[0] == 1.0
            and pl.sigmas_video[-1] == 0.0
            and pl.sigmas_audio[-1] == 0.0
        )


def test_runs_tile_the_sequence_and_timesteps_are_two_values():
    pl = pipeline.plan(_req(), n_text=12)
    assert pl.runs[0][0] == 0 and pl.runs[-1][1] == pl.packed.seq_len
    assert all(a[1] == b[0] for a, b in zip(pl.runs, pl.runs[1:], strict=False))
    assert [r[2] for r in pl.runs] == [
        layout.TEXT_TAG,
        layout.AUDIO_TAG,
        layout.VIDEO_TAG,
    ]
    for uniq, inv in zip(pl.step_timesteps, pl.step_index, strict=True):
        assert 1 <= len(uniq) <= 2 and inv.shape == (pl.packed.seq_len,)
    # the first step is pure noise: t = 1 - sigma = 0 for both modalities, so they share one timestep
    assert pl.step_timesteps[0].tolist() == [0.0]


def test_latent_geometry_of_a_request():
    req = _req()
    assert (req.latent_frames, req.latent_h, req.latent_w, req.audio_latents) == (
        7,
        10,
        16,
        37,
    )


def test_euler_update_matches_the_numpy_reference():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((6, 4)).astype(np.float32)
    v = rng.standard_normal((6, 4)).astype(np.float32)
    got = np.array(pipeline._euler(mx.array(x), mx.array(v), 0.3, 0.7, 0.55))
    np.testing.assert_allclose(
        got, layout.euler_blend(x, v, 0.3, 0.7, 0.55), rtol=1e-6, atol=1e-6
    )


def test_rows_to_latents_round_trip():
    req = _req()
    rng = np.random.default_rng(5)
    video = rng.standard_normal((1, 24, 7, 10, 16)).astype(np.float32)
    rows = mx.array(layout.patchify_video(video))
    audio = rng.standard_normal((37 * 2, 32)).astype(np.float32)
    v, a = pipeline.to_latents(req, rows, mx.array(audio))
    np.testing.assert_array_equal(v, video)
    assert a.shape == (2, 32, 37)
    np.testing.assert_array_equal(
        a[1, :, 5], audio[37 + 5]
    )  # channel-major rows -> (channel, latent channel, time)


def test_denormalise_broadcasts_per_channel():
    z = np.ones((1, 24, 2, 3, 3), np.float32)
    out = pipeline.denormalise(z, list(range(24)), [2.0] * 24)
    assert out[0, 5, 0, 0, 0] == 7.0
    za = np.ones((2, 32, 4), np.float32)
    assert pipeline.denormalise(za, [1.0] * 32, [3.0] * 32)[1, 0, 0] == 4.0


def test_initial_noise_is_seeded_and_shaped():
    req = _req()
    v1, a1 = pipeline.initial_noise(req)
    v2, a2 = pipeline.initial_noise(req)
    assert v1.shape == (7 * 5 * 8, 96) and a1.shape == (74, 32)
    assert mx.array_equal(v1, v2).item() and mx.array_equal(a1, a2).item()
    v3, _ = pipeline.initial_noise(pipeline.Request(256, 160, 22, 6, 8))
    assert not mx.array_equal(v1, v3).item()


@pytest.mark.parametrize("bad", [(768, 448, 124, 0), (770, 448, 124, 6)])
def test_validation_still_applies(bad):
    with pytest.raises(ValueError):
        layout.validate_request(*bad)


def test_res_weights_are_the_euler_weight_split_in_two():
    # h (b1 + b2) = 1 - e^-h: with a constant clean estimate the second-order step is the first-order one
    for sig, nxt, prev in ((0.9, 0.7, 0.97), (0.5, 0.3, 0.75), (0.2, 0.05, 0.4)):
        decay, c1, c2 = pipeline.res_weights(sig, nxt, prev)
        assert decay == pytest.approx(nxt / sig)
        assert c1 + c2 == pytest.approx(1.0 - nxt / sig, rel=1e-9)


def test_res_weights_reduce_to_adams_bashforth_2_for_small_equal_steps():
    # equal spacing in t = -log(sigma) and h -> 0: x' = x + h (3/2 x0 - 1/2 x0_prev)
    h = 1e-4
    sig = 0.6
    nxt, prev = sig * np.exp(-h), sig * np.exp(h)
    _decay, c1, c2 = pipeline.res_weights(sig, nxt, prev)
    assert c1 / h == pytest.approx(1.5, rel=1e-3) and c2 / h == pytest.approx(
        -0.5, rel=1e-3
    )


def test_unknown_solver_is_rejected():
    with pytest.raises(ValueError, match="solver"):
        next(
            pipeline.denoise_stepped(
                None, pipeline.plan(_req(), 4), None, None, None, solver="heun"
            )
        )  # type: ignore[arg-type]


def test_initial_noise_follows_the_reference_draw_order():
    """Same global seed, video (1,24,T,H,W) then audio (1,32,2,Na): the exact draws the mlx-h3 reference makes."""
    req = _req()
    v, a = pipeline.initial_noise(req)
    mx.random.seed(req.seed)
    vref = mx.random.normal((1, 24, req.latent_frames, req.latent_h, req.latent_w))
    aref = mx.random.normal((1, 32, 2, req.audio_latents))
    assert np.array_equal(np.array(v), layout.patchify_video(np.array(vref)))
    na = req.audio_latents
    assert np.array_equal(np.array(a)[na + 3], np.array(aref)[0, :, 1, 3])
