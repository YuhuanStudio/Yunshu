"""SPEC-41 parity: our MLX DiT (python/yunshu_engine/h3) vs mlx-h3 (the oracle, NOT shipped) on the same q8 checkpoint,
the same packed sequence and one denoise step: relative L2 of the video / audio velocities, plus the rotary positions.

gpuq only (--mem-gb 48 --serving-ok is enough for the small shape). PYTHONPATH must hold python/ and <mlx-h3>/src.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from yunshu_verify import paths as host  # noqa: E402


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dit",
        default=str(host.H3_AUX / "mlx-8bit/dit_fl2va_a8g32.safetensors"),
    )
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=160)
    ap.add_argument("--frames", type=int, default=22)
    ap.add_argument("--text", type=int, default=24)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from yunshu_engine.h3 import layout, pipeline
    from yunshu_engine.h3.weights import load_dit

    req = pipeline.Request(
        a.width, a.height, layout.align_num_frames(a.frames), a.steps, 7
    )
    pl = pipeline.plan(req, a.text)
    rng = np.random.default_rng(0)
    text = rng.standard_normal((a.text, 5120)).astype(np.float32)
    video_rows, audio_rows = pipeline.initial_noise(req)
    mx.eval(video_rows, audio_rows)
    res: dict = {
        "seq_len": pl.packed.seq_len,
        "n_text": a.text,
        "n_video": pl.n_video,
        "n_audio": pl.n_audio,
    }

    # ---- ours
    t0 = time.perf_counter()
    dit = load_dit(a.dit)
    res["load_s"] = time.perf_counter() - t0
    dit.precompute(pl.step_timesteps)
    dit.drop_adaln()
    refined = dit.refine_text(mx.array(text))
    from yunshu_engine.h3.dit import rope_tables

    rope = rope_tables(pl.packed.position_ids, dit.cfg)

    def run(text_in):
        x = dit.embed(video_rows, audio_rows, text_in)
        gen = dit.forward_stepped(
            a.step,
            x,
            pl.runs,
            pl.step_index[a.step],
            rope,
            n_text=pl.n_text,
            n_audio=pl.n_audio,
            blocks_per_slice=7,
        )
        n = 0
        while True:
            try:
                next(gen)
                n += 1
            except StopIteration as stop:
                v, au = stop.value
                mx.eval(v, au)
                return np.array(v), np.array(au), n

    ours_v, ours_a, res["yields"] = run(refined)
    ours_refined = np.array(refined.astype(mx.float32))
    # same weights, float32 activation stream: tells which side of the comparison carries the bf16 rounding
    ours32_v, ours32_a, _ = run(refined.astype(mx.float32))
    res["ours_bf16_vs_f32_video_rel_l2"] = rel_l2(ours_v, ours32_v)
    res["ours_bf16_vs_f32_audio_rel_l2"] = rel_l2(ours_a, ours32_a)
    dit = refined = None
    mx.clear_cache()

    # ---- SSD streaming: same forward, blocks read from the file one at a time
    from yunshu_engine.h3.weights import load_dit as load_streamed

    t0 = time.perf_counter()
    sdit = load_streamed(a.dit, stream=True)
    sdit.precompute(pl.step_timesteps)
    sdit.drop_adaln()
    srefined = sdit.refine_text(mx.array(text))
    mx.reset_peak_memory()
    sx = sdit.embed(video_rows, audio_rows, srefined)
    sgen = sdit.forward_stepped(
        a.step,
        sx,
        pl.runs,
        pl.step_index[a.step],
        rope,
        n_text=pl.n_text,
        n_audio=pl.n_audio,
        blocks_per_slice=7,
    )
    while True:
        try:
            next(sgen)
        except StopIteration as stop:
            sv_, sa_ = stop.value
            break
    res["stream_forward_s"] = time.perf_counter() - t0
    res["stream_peak_gib"] = mx.get_peak_memory() / 2**30
    res["stream_vs_resident_video_max_abs"] = float(
        np.abs(np.array(sv_) - ours_v).max()
    )
    res["stream_vs_resident_audio_max_abs"] = float(
        np.abs(np.array(sa_) - ours_a).max()
    )
    sdit = srefined = None
    mx.clear_cache()

    # ---- oracle
    from mlx_h3 import layout as ol
    from mlx_h3 import loading
    from mlx_h3 import model as om

    packed = ol.pack(
        text_len=a.text,
        latent_t=req.latent_frames,
        latent_h=req.latent_h,
        latent_w=req.latent_w,
        audio_t=req.audio_latents,
    )
    pos_theirs = np.array(packed.positions, dtype=np.float64)
    res["positions_max_abs_diff"] = float(
        np.abs(pos_theirs - pl.packed.position_ids).max()
    )
    oracle = loading.load_dit(a.dit)
    refined_t = oracle.refine_text(mx.array(text).astype(mx.bfloat16))
    res["refined_text_rel_l2"] = rel_l2(
        ours_refined, np.array(refined_t.astype(mx.float32))
    )
    video_lat = mx.array(
        layout.unpatchify_video(
            np.array(video_rows), req.latent_frames, req.latent_h, req.latent_w
        )
    )
    audio_lat = om.unpack_audio(audio_rows)
    sv, sa = float(pl.sigmas_video[a.step]), float(pl.sigmas_audio[a.step])
    v_t, a_t = oracle(video_lat, audio_lat, refined_t, packed, sv, sigma_audio=sa)
    theirs_v = np.array(om.patchify_video(v_t.astype(mx.float32), (1, 2, 2)))
    theirs_a = np.array(om.pack_audio(a_t.astype(mx.float32)))
    res["oracle_vs_ours_f32_video_rel_l2"] = rel_l2(theirs_v, ours32_v)
    res["oracle_vs_ours_f32_audio_rel_l2"] = rel_l2(theirs_a, ours32_a)
    res["video_velocity_rel_l2"] = rel_l2(ours_v, theirs_v)
    res["audio_velocity_rel_l2"] = rel_l2(ours_a, theirs_a)
    res["video_velocity_norm"] = float(np.linalg.norm(theirs_v))
    res["peak_gib"] = mx.get_peak_memory() / 2**30
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
