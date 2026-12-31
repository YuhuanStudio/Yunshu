# MLX pin

Yunshu requires the official PyPI release of MLX, exactly (`mlx==X` in `pyproject.toml`, resolved in `uv.lock`); the published package carries
the same requirement. The engine's own Metal kernels (NAX prefill, quantized matmul, gated delta) are written against that build, so a tree must
run with the MLX it names: an older tree on a newer MLX (or the reverse) fails at the first kernel compile with an error such as
`nax_prefill_lane_tgp_impl ... requires 14 arguments, but 13 were provided`.

`yunshu-verify ab`, `refequiv` and `quality` check this before queueing: each arm's requirement (or, for an older tree, its git pin) is compared
with the MLX build installed for the python that arm runs in, and a mismatch is refused. Pick a base with the same MLX, or give the arm its own
venv.

## An arm with its own venv

An A/B of a different MLX (or another dependency upgrade) gives the arm its own environment: create `<arm checkout>/.venv` (`uv sync --frozen
--extra vision --extra compression --dev`), and add an empty `.verify-own-venv` file at the checkout root. The arm's server then runs on that
python, the pin check reads that venv, and the result carries a fingerprint of its wheels so it never reuses another build's verdict. See
"Own-venv arms" in `VERIFICATION.md`.

## Upgrading

Change `mlx==X` and `override-dependencies`, run `uv lock`, then qualify on an own-venv arm: `just vendor-check` (every patched and derived
source), the `quality` gate on Qwen4-35B and Qwen3.8-27B, a speed A/B on both, and the family smokes. Save `uv pip freeze` of a shared venv
before swapping it. Cached reference captures made under the other MLX are baselines of that build only.
