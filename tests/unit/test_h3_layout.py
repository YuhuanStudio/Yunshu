"""MiniMax-H3 request geometry (SPEC-41): frame / latent arithmetic, the packed ``[text | audio | video]`` layout, rotary
positions, the sigma schedule and the Euler update. Numpy only: no MLX, no weights."""

from __future__ import annotations

import numpy as np
import pytest

from yunshu_engine.h3 import layout


def test_frame_alignment_is_17n_plus_5():
    assert layout.align_num_frames(1) == 5
    assert layout.align_num_frames(22) == 22
    assert layout.align_num_frames(23) == 39
    assert layout.align_num_frames(124) == 124  # 17 * 7 + 5
    assert layout.frames_for_seconds(10) == 243  # 10.125 s, as the reference rounds it
    assert layout.frames_for_seconds(15) == 362


def test_latent_counts():
    assert layout.video_latent_frames(22) == 7
    assert layout.video_latent_frames(124) == 37
    assert layout.video_latent_frames(362) == 107
    assert layout.audio_latent_frames(120) == 200  # 5 s * 40 Hz
    with pytest.raises(ValueError):
        layout.video_latent_frames(100)


def test_validate_request_limits():
    assert layout.validate_request(768, 448, 124, 20) == 124
    for bad in (
        (770, 448, 124, 20),
        (1536, 1024, 124, 20),
        (768, 448, 400, 20),
        (768, 448, 124, 0),
    ):
        with pytest.raises(ValueError):
            layout.validate_request(*bad)


def test_packed_layout_rows_and_order():
    p = layout.build_packed(
        num_text=10, latent_frames=7, latent_h=10, latent_w=16, audio_latents=37
    )
    rows_per_frame = 5 * 8
    assert p.seq_len == 10 + 37 * 2 + 7 * rows_per_frame
    assert list(p.text_indices) == list(range(10))
    assert p.audio_indices[0] == 10 and len(p.audio_indices) == 74
    assert p.video_indices[0] == 10 + 74 and p.video_indices[-1] == p.seq_len - 1
    tags = p.token_tags
    assert set(tags[:10]) == {layout.TEXT_TAG}
    assert set(tags[10:84]) == {layout.AUDIO_TAG}
    assert set(tags[84:]) == {layout.VIDEO_TAG}


def test_positions_follow_the_reference_clock():
    n_text = 6
    p = layout.build_packed(n_text, 7, 10, 16, 37)
    pos = p.position_ids
    assert pos.dtype == np.float64 and pos.shape == (p.seq_len, 3)
    assert list(pos[:n_text, 0]) == list(range(n_text))
    # audio: one clock unit per latent, both channels start at the text length, no height axis
    audio = pos[n_text : n_text + 74]
    assert (
        audio[0, 0] == n_text and audio[36, 0] == n_text + 36 and audio[37, 0] == n_text
    )
    assert (audio[:, 1] == 0).all()
    assert audio[0, 2] != audio[-1, 2]  # pinned to the two extremes of the width grid
    # video: frame 0 at the text length, spacing 5/3 * (1, 4, 4, 4, 4) between latent frames
    video = pos[n_text + 74 :]
    t = video[:, 0].reshape(7, -1)[:, 0]
    assert t[0] == n_text
    np.testing.assert_allclose(np.diff(t), 5 / 3 * np.array([1, 4, 4, 4, 4, 1]))
    # the spatial grid of a frame is identical for every frame and centred on the unit square scaled by 32
    f0, f1 = video[:40, 1:], video[40:80, 1:]
    np.testing.assert_array_equal(f0, f1)
    assert f0[:, 0].min() >= 0 and f0[:, 0].max() < 32


def test_patchify_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 24, 7, 10, 16)).astype(np.float32)
    rows = layout.patchify_video(x)
    assert rows.shape == (7 * 5 * 8, 96)
    np.testing.assert_array_equal(layout.unpatchify_video(rows, 7, 10, 16), x)
    # first row = the 2x2 patch at (frame 0, 0, 0), channel-major then patch row-major
    np.testing.assert_array_equal(rows[0].reshape(24, 2, 2), x[0, :, 0, :2, :2])


def test_sigma_schedule():
    for shift in (12.0, 3.0):
        s = layout.sigma_schedule(20, shift)
        assert len(s) == 20 and s[0] == np.float32(1.0) and s[-1] == 0.0
        assert (np.diff(s) < 0).all()
    # the shift pushes the video grid towards high noise: at the midpoint video sigma > audio sigma > 0.5
    v, a = layout.sigma_schedule(21, 12.0), layout.sigma_schedule(21, 3.0)
    assert v[10] > a[10] > 0.5
    assert layout.sigma_schedule(2, 12.0).tolist() == [1.0, 0.0]


def test_row_timesteps_text_inherits_video():
    p = layout.build_packed(4, 7, 10, 16, 37)
    uniq, inv = layout.row_timesteps(
        p.seq_len, p.video_indices, p.audio_indices, 0.25, 0.5
    )
    assert uniq.tolist() == [0.25, 0.5]
    assert (
        (inv[p.text_indices] == 0).all()
        and (inv[p.video_indices] == 0).all()
        and (inv[p.audio_indices] == 1).all()
    )
    uniq, inv = layout.row_timesteps(
        p.seq_len, p.video_indices, p.audio_indices, 0.5, 0.5
    )
    assert uniq.tolist() == [0.5] and (inv == 0).all()


def test_euler_blend_endpoints_and_velocity_form():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5, 3)).astype(np.float32)
    v = rng.standard_normal((5, 3)).astype(np.float32)
    sigma = 0.6
    # last step (sigma_next = 0) returns x0 = x + sigma * v
    np.testing.assert_allclose(
        layout.euler_blend(x, v, 1 - sigma, sigma, 0.0), x + sigma * v, rtol=1e-6
    )
    # the blend equals the velocity form x + (sigma - sigma_next) * v
    nxt = 0.35
    np.testing.assert_allclose(
        layout.euler_blend(x, v, 1 - sigma, sigma, nxt),
        x + (sigma - nxt) * v,
        rtol=1e-5,
        atol=1e-6,
    )
