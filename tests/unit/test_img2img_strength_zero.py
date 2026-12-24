"""(MED): denoise_strength=0.0 did NOT keep the source — it injected noise.

img2img/inpaint compute start_step = int(num_steps*(1-strength)) then clamp
max(0, min(start_step, num_steps-1)). For strength=0 that clamp forces
start_step=num_steps-1, so the loop runs ONE denoise step with the blend
(1-sigma_start)*source + sigma_start*noise where sigma_start=sigmas[num_steps-1] is
NON-zero (≈0.51 at the Turbo 4-step default) — the source is heavily re-rendered,
contradicting the docstring + /images router "0.0 = keep source" contract.

special-cases strength<=0 → start_step=num_steps BEFORE the clamp, so the loop
is empty and the blend reads sigma_start=sigmas[num_steps]=0.0 → pure source. Applied
to BOTH img2img and inpaint (consistent siblings).
"""

from __future__ import annotations

from yunshu_engine.image_engine import ImageGenEngine, img2img_schedule


def test_sigmas_have_trailing_zero_sentinel():
    # the fix's correctness relies on sigmas[num_steps] == 0.0 (empty-loop blend = pure source)
    eng = ImageGenEngine.__new__(ImageGenEngine)
    eng._diffusion_scheduler_type = None
    for n in (4, 8, 20):
        sig = eng._resolve_sigmas(n, 1024, 1024)
        assert len(sig) == n + 1
        assert float(sig[n]) == 0.0, f"sigmas[{n}] must be the trailing 0 sentinel"
        assert float(sig[n - 1]) > 0.0  # the wrongly-used noise level (the old bug)


def _schedule(steps, strength):
    eng = ImageGenEngine.__new__(ImageGenEngine)
    eng._diffusion_scheduler_type = None
    return img2img_schedule(
        lambda n: eng._resolve_sigmas(n, 1024, 1024), steps, strength
    )


def test_strength_zero_keeps_the_source_and_one_is_text_to_picture():
    sigmas, start = _schedule(4, 0.0)
    assert (start, float(sigmas[start])) == (4, 0.0)
    sigmas, start = _schedule(4, 1.0)
    assert start == 0 and len(sigmas) == 5


def test_strength_is_not_quantized_to_the_step_grid():
    starts = []
    for strength in (0.3, 0.5, 0.8, 0.9, 0.99):
        sigmas, start = _schedule(8, strength)
        assert (start, len(sigmas)) == (0, 9)  # the asked steps all run
        assert float(sigmas[8]) == 0.0
        starts.append(float(sigmas[0]))
    assert starts == sorted(starts) and starts[0] < starts[-1]
    full = float(_schedule(8, 1.0)[0][0])
    assert starts[-1] < full  # below 1 the source is never thrown away
