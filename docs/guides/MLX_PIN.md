# MLX pin

Yunshu's `main` pins MLX to a git commit of `ml-explore/mlx` (`[tool.uv.sources] mlx` in `pyproject.toml`, resolved in `uv.lock`), not to a
PyPI release. The engine's own Metal kernels (NAX prefill, quantized matmul, gated delta) are written against that build, so a tree must run
with the MLX it pins: an older tree on a newer MLX (or the reverse) fails at the first kernel compile with an error such as
`nax_prefill_lane_tgp_impl ... requires 14 arguments, but 13 were provided`.

`yunshu-verify ab` and `refequiv` check this before queueing: each arm's pin is compared with the MLX build installed for the python that arm
runs in, and a mismatch is refused with exit code 2. Pick a base at or after the commit that introduced the pin, or give the arm its own venv.

## Installing the pinned build into a shared venv

The pin is a source build, so a normal `uv sync` would compile MLX from source (cmake and the Metal toolchain, tens of minutes) or fail, and it
replaces any wheel you installed. Build the wheel once, then install it by name:

```bash
export UV_NO_SYNC=1                                   # also for any manual `uv run` in that checkout
uv pip uninstall --python <venv>/bin/python mlx-metal # first: the old split package owns libmlx.dylib / mlx.metallib
uv pip install   --python <venv>/bin/python --no-deps <path-to>/mlx-<version>+<commit>-<tags>.whl
<venv>/bin/python -c "import importlib.metadata as m; print(m.version('mlx'))"   # ends in +<commit>, metadata only
```

Never run `uv sync` / `just setup` in a checkout whose venv is shared: `--no-deps` is what keeps `mlx-vlm`, `mlx-lm` and the extras untouched.
The wheel is tagged for one Python and macOS release (for example cp314, macosx 27): it installs nowhere else.

## An arm with its own venv

An A/B of a different MLX (or another dependency upgrade) gives the arm its own environment: create `<arm checkout>/.venv`, install the build
there, and add an empty `.verify-own-venv` file at the checkout root. The arm's server then runs on that python, the pin check reads that venv,
and the result carries a fingerprint of its wheels so it never reuses another build's verdict. See "Own-venv arms" in `VERIFICATION.md`.

## Rolling back

```bash
uv pip uninstall --python <venv>/bin/python mlx
uv pip install   --python <venv>/bin/python --no-deps mlx==<previous release> mlx-metal==<previous release>
uv pip freeze --python <venv>/bin/python | diff <freeze saved before the swap> -   # empty
```

Save `uv pip freeze` before any swap. In the repository, reverting the merge that added the pin (`pyproject.toml`, `uv.lock`, `vendor.json`)
restores the release requirement. Clear cached reference captures made under the other MLX: they are baselines of that build only.
