# Which MLX version Yunshu uses

Yunshu requires one exact official MLX release: `mlx==X` in `pyproject.toml`, resolved in `uv.lock`. The published package carries the same requirement.

The reason is that the engine's own Metal kernels (NAX prefill, quantized matmul, gated delta) are written against that build. A source tree run with another MLX fails at the first kernel compile, with an error such as `nax_prefill_lane_tgp_impl ... requires 14 arguments, but 13 were provided`.

`yunshu-verify ab`, `refequiv` and `quality` check this before they queue a job. They compare each arm's requirement with the MLX installed for the Python that arm runs in, and refuse a mismatch. Pick a base with the same MLX, or give the arm its own environment.

## Give an arm its own environment

Use this to compare two MLX versions, or another dependency upgrade.

1. In the arm's checkout, create `.venv`:

   ```bash
   uv sync --frozen --extra vision --extra compression --dev
   ```

2. Add an empty file `.verify-own-venv` at the checkout root.

The arm's server then runs on that Python, and the check reads that environment. The result carries a fingerprint of its wheels, so it never reuses another build's verdict. See [A/B runs](VERIFICATION.md#ab-runs).

## Upgrade MLX

1. Change `mlx==X` and `override-dependencies` in `pyproject.toml`.
2. Run `uv lock`.
3. Qualify on an own-venv arm:
   - `just vendor-check`, which reads every patched and derived source;
   - the `quality` gate on Qwen4-35B and Qwen3.8-27B;
   - a speed A/B on both;
   - the family smoke tests.

Save `uv pip freeze` of a shared environment before you swap it. Reference captures made under the old MLX are baselines of that build only.
