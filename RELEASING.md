# Releasing Yunshu

Versions go up in small steps. A patch (`0.1.1`, `0.1.2`) carries fixes and improvements. A minor
(`0.2.0`) marks a real capability jump. Nothing is published except by the steps below, run by a
maintainer.

## One-time setup (maintainer)

1. **PyPI trusted publishing.** On pypi.org, add a trusted publisher for project `yunshu`:
   - owner `YuhuanStudio`, repository `Yunshu`
   - workflow `release.yml`, environment `pypi`

   No API token is stored anywhere.
2. **GitHub environment.** Create an environment named `pypi` under the repository settings, with no
   required reviewers: a pushed tag publishes without a manual approval step (trusted publishing
   needs the environment name only).

## Cut a release

Between releases `main` carries the next version as a PEP 440 development version (`0.1.6.dev0`), so a wheel
built from `main` never claims an unreleased number. Prepare the release version in `pyproject.toml` (drop the
`.devN` suffix) and the dated CHANGELOG entry, then commit them; after the tag, set `main` to the next `.dev0`.
All verification must refer to that final commit; changes afterward need another check.

Every push to `main` is a release (decided 2026-11-10):

- **Dev release** (`vX.Y.Z.devN`, every push between patch releases): bump `.devN` in `pyproject.toml`
  and `uv.lock`, run ci-local only, tag, push. PyPI publishes a pre-release (`pip install --pre`), the
  GitHub release is a prerelease built from `[Unreleased]`. No gate, M3 sweep or agentcompat.
- **Patch release** (`vX.Y.Z`, about every 2-3 days): the full, optimized check below.

```bash
# Dev release
scripts/dev/release_check main --dev --label-prefix dev018
git tag -a v0.1.8.dev1 -m "Yunshu 0.1.8.dev1"
git push origin main v0.1.8.dev1

# Patch release: CI first, then gate + M3 sweep + agent compatibility (+ agentbench at -3,
# informational). Checks that passed on an earlier commit with the same runtime code (only
# docs/, tests/, .github/ or *.md changed since) are reused, not rerun.
scripts/dev/release_check main --label-prefix release018
# Preview only (no CI, no GPU jobs):
scripts/dev/release_check main --dry-run

# Only after ci-local, gate, m3sweep and agentcompat PASS:
git tag -a v0.1.8 -m "Yunshu 0.1.8"
git push origin main v0.1.8
```

Run the gate from the checkout of the commit being pushed. Never run `gate.sh`
directly: `yunshu-verify gate` submits through gpuq and preserves successful stage evidence.
`release_check` keeps its SHA-keyed evidence under `/Volumes/P5Plus/yunshu-build/release-check/` and pins a clean tree and prints the pending agentbench collect command;
collect it later and record its quality/regression verdict even though it does not
block the release. CPU-only workers use `--dry-run` exclusively.

The release workflow then does the following:

1. Checks that the tag matches `pyproject.toml` and that `CHANGELOG.md` has an entry for the tagged version.
2. Runs ruff, mypy, console type checks/tests/build and the unit tests on an Apple Silicon runner.
3. Builds the sdist and wheel, runs `twine check`, and installs the wheel into a clean tool env.
4. Publishes to PyPI through the `pypi` environment (trusted publishing, no approval step).
5. Opens a **draft** GitHub release with the changelog section as its notes. Review the draft and
   publish it. Publishing the release also runs the macOS unit-test job in `ci.yml`.

If something fails before step 4, nothing was published. Delete the tag, fix the problem, and tag
again:

```bash
git push --delete origin v0.1.5 && git tag -d v0.1.5
```

A version that reached PyPI cannot be re-uploaded. Fix forward with the next patch version.

## Pinned upstream wheels (every release that moves a `[tool.uv.sources]` pin, and the first after a long gap)

**What `release.yml` does (2026-12-22):** before the build, `scripts/release/release_metadata.py pin` makes mlx-vlm,
mlx-lm and mlx-audio exact (`==` their `uv.lock` versions) in the published metadata. After the build it installs the
wheel from a fresh resolve into an empty venv, compares the installed MLX stack (mlx included) with `uv.lock`
(`release_metadata.py verify`, fail closed) and serves a tiny model from that venv (`install_smoke.py`). While mlx is a
git pin the published requirement is only `mlx>=0.32.5.dev0`, so the comparison FAILS and nothing is published: that is
intended until the MLX requirement is decided. The pinned-wheel steps below are still run by hand.

PyPI has no wheel for a pinned upstream commit and refuses direct-URL requirements, so the release ships its own
(user decision 2026-11-22, design in `scripts/release/pinned_wheels.py`):

```bash
OUT=/Volumes/P5Plus/yunshu-build/pkg/wheels
python scripts/release/pinned_wheels.py build  --out $OUT     # one wheel per pin (mlx: universal macosx_14_0 and NAX macosx_26_0)
python scripts/release/pinned_wheels.py yunshu --out $OUT     # sdist + wheel with exact pins (see below)
python scripts/release/pinned_wheels.py check  --out $OUT     # pins, wheel versions and requirements agree
```

The wheels go up as assets of a GitHub release tagged `deps-mlx-<sha8>` (they belong to the pin, not to a Yunshu
version); users install with `--find-links https://github.com/YuhuanStudio/Yunshu/releases/expanded_assets/deps-mlx-<sha8>`
and the Homebrew formula passes the same URL to its pip call. The exact `==X+sha` pin makes a missing find-links fail
loudly instead of installing a different mlx. Uploading assets and publishing the Yunshu sdist need the maintainer's OK.

Two mlx versions per pin: the universal wheel `X+<sha>` (macosx_14_0, no NAX) and the NAX wheel `X+<sha>.nax`
(macosx_26_0 tag, deployment target 26.2). The NAX binaries carry minos 26.2, which dyld refuses on 26.0/26.1, and
pip/uv cannot express a `macosx_26_2` tag, so the released requirement picks by marker:
`mlx==X+<sha>.nax; platform_release >= '25.2'` and `mlx==X+<sha>; platform_release < '25.2'`.

Released metadata also pins, from `uv.lock`, the exact version of every package `vendor.json` patches (mlx-lm,
mlx-vlm, mlx-audio) and mlx-audio beside mlx-vlm in the vision/omni extras (mlx-vlm pulls it in): a release installs
what the gate tested. `pyproject.toml` keeps ranges for development.

Known risk: the marker assumes macOS 26.2 is Darwin 25.2 (Apple's macOS N = Darwin N-1 convention). It was checked
only against the source and on a macOS 27 host, not on 26.x hardware. Before the first release, confirm on a 26.1 and
a 26.2 Mac that the installer picks the universal and the NAX wheel respectively and that the mlx core module loads.

## After the release

- Check that the install works: `uv tool install "yunshu[vision]"` in a clean shell, then
  `yunshu doctor`.
- Update the Homebrew formula in the shared tap: the `sha256` of the sdist PyPI now serves, then
  copy `packaging/homebrew/yunshu.rb` to `Formula/yunshu.rb` in
  [YuhuanStudio/homebrew-tap](https://github.com/YuhuanStudio/homebrew-tap)
  ([steps](packaging/homebrew/README.md)).


## Start the next cycle: sync dependencies and upstream

Right after a release, before new feature work, the next version starts from current upstream:

1. **Dependencies.** `uv lock --upgrade` (MLX, mlx-lm, mlx-vlm, transformers, llguidance and the rest), then
   `just test && just lint`. MLX releases can change numerics: re-check speculative output equals plain output on
   the 27B, the paired accuracy set agrees within one question, and decode / TTFT on the standard cells did not
   regress. Record the before / after in `docs/reports/PERF_TREND.md`.
2. **Vendored and patched code.** Pull every reference clone and run `just vendor-check`: each vendored kernel,
   ported file and upstream monkeypatch in `vendor.json` whose upstream source changed is reviewed, re-synced or
   re-justified. Drop local patches that upstream now makes unnecessary.
3. **Upstream changes worth taking.** Read the release notes / merged PRs since the last sync of MLX, mlx-lm,
   mlx-vlm and the engines we compare with or learn from. List bug fixes that affect us, new kernels or features,
   and new ideas, with links, as backlog items for the cycle.
4. Land the sync as its own merge with the measurements above, so later regressions can be bisected to it.


## Release notes contract

Keep the next draft under `[Unreleased]` until a maintainer cuts the release.
Use this order (including headings with no changes):

1. One paragraph explaining what users gain and which package contains it.
2. `### Upgrade notes / breaking changes`: commands or configuration users must
   change, changed defaults, errors, cache invalidation and removed settings.
3. `### Highlights`: 3–6 short bullets, user benefit first; link every measured
   number to a dated benchmark and identify its workload.
4. `### Performance`: machine, checkpoint, metric/workload, before → after,
   source link. Separate cold, repeated and follow-up TTFT from decode speed.
5. `### Added`, `### Changed`, `### Fixed`, `### Security`: one or two lines per
   item in user language. Use public setting names where users need them.
6. A compare footer from the previous version to the new version (main for drafts).

This combines curated highlights used by vLLM and mlx-lm, concise user-facing
changes used by Ollama, and upgrade instructions used by SGLang. Their formats
vary; Yunshu's template is a local convention, not a claim that every project
uses identical headings. Avoid implementation nicknames and unshipped claims.

### Notes review checklist

- [ ] Review `git log <previous-tag>..main`; distinguish landed changes from branches.
- [ ] Reconcile numbers with `docs/reports/PERF_TREND.md` and link `docs/BENCHMARKS.md`.
- [ ] State machine, checkpoint, modes, sample/repetition count and correctness limits.
- [ ] Include workload regressions; never add gains across separate experiments.
- [ ] Resolve every TODO before a release; a draft keeps the `.devN` package version.
- [ ] Explain migration actions, dependency floors and deprecations explicitly.
- [ ] Run public-doc tests and inspect rendered notes for the intended release:

  ```bash
  uv run pytest tests/unit/test_public_docs.py tests/unit/test_release_notes.py -q
  uv run python scripts/release/notes.py 0.1.2 --output /path/to/review-notes.md
  ```

- [ ] Inspect the draft's install commands and comparison before publishing.
  `scripts/release/notes.py` adds pinned pip/uv commands, Homebrew instructions
  (with tap-delay caveat), and the previous-version comparison automatically.
- [ ] Treat historical note rewrites as editorial proposals: preserve published
  behavior, dates and measurement caveats, and review their diff separately.

## Compatibility and deprecation policy

Pre-1.0 does not make silent breakage acceptable. A user-facing removal or changed
API/default needs an upgrade note naming its replacement and effect. Prefer a
warning and at least one published release of overlap for stable settings and CLI
options; if security or correctness requires immediate removal, explain why.
Experimental settings may be retired after their recorded decision, but still
list user-visible removals. Python internals are not a stable embedding API.
Security fixes target main and the latest release, as described in SECURITY.md.

## Verify the exact release candidate

Run `nice -n 15 scripts/dev/ci-local <candidate-sha>` before tagging to catch
clean-install and sandbox/path-dependent failures. Use committed SHAs for `yunshu-verify ab`
arms; the base and candidate must differ.
Read every completed job's exit status and final evidence record. Resume a failed
stage after fixing infrastructure instead of rerunning already passed stages.

On the shared GPU queue, priorities are non-positive: designated snapshot/sync
jobs use 0, other work -1 (>=80 GB: -2). `--gate` admits a gate ahead of the same
priority's backlog. Timing cells require quiet admission; correctness cells do not.
A CPU-only documentation candidate can use `yunshu-verify preflight --base <parent> --cand <commit>`; it does not
certify engine output or performance. See [Contributing](CONTRIBUTING.md) and
[verification](docs/guides/VERIFICATION.md) for the development checks.
