# Releasing Yunshu

For maintainers. Pushing a version tag publishes to PyPI without a further question, so run the checks first.

Versions go up in small steps. A patch (`0.2.1`) carries fixes and improvements. A minor (`0.3.0`) marks a real
capability jump. Every push of `main` is followed by a release:

- **Dev release** (`vX.Y.Z.devN`): the pushes between patch releases. Published to PyPI as a pre-release.
- **Patch or minor release** (`vX.Y.Z`): the full checks below.

## One-time setup

1. On pypi.org, add a trusted publisher for the project `yunshu`: owner `YuhuanStudio`, repository `Yunshu`,
   workflow `release.yml`, environment `pypi`. No API token is stored.
2. In the repository settings, create an environment named `pypi` with no required reviewers.

## Before any release

Set the shared folders for the tools. The checks run models, so they need a Mac with a lot of memory.

```bash
export GPUQ_DIR="$HOME/.cache/yunshu/gpuq"
export YV_BUILD_ROOT="$HOME/yunshu-ci/build"
```

`release_check` also needs the model paths of the [release gate](frontend/docs/developers/release-gate.mdx) and, for the
second-Mac sweep, `git config yunshu.m3-host user@address`.

Check that no commit carries a private address:

```bash
git log origin/main..main --format='%ae' | sort -u
```

## Dev release

1. Set the next `.devN` version in `pyproject.toml`, update `uv.lock` and commit. `CHANGELOG.md` must have an
   `## [Unreleased]` section.
2. Check, tag and push:

```bash
scripts/dev/release_check main --dev --label-prefix dev021
git tag -a v0.2.1.dev1 -m "Yunshu 0.2.1.dev1"
git push origin main v0.2.1.dev1
```

`--dev` runs only `scripts/dev/ci-local`. The release workflow makes a GitHub pre-release from `[Unreleased]`.

## Patch or minor release

1. Drop the `.devN` suffix in `pyproject.toml`, date the `CHANGELOG.md` section with the version and commit.
2. Go through the [release checklist](frontend/docs/developers/release-readiness.mdx).
3. Check that exact commit. All later results refer to it, so any change means checking again.

```bash
scripts/dev/release_check <sha> --dry-run
scripts/dev/release_check <sha> --label-prefix release021
```

`release_check` runs `ci-local`, then the release gate, the second-Mac sweep and the agent compatibility check. All of
these must pass. It also submits the agent benchmark, which does not block. It prints the command that collects that
result; run it later and write the result down. A GPU check that already passed on a commit differing only in `docs/`,
`tests/`, `.github/` or Markdown files is reused. `--no-reuse` turns that off.

4. Push `main`, wait for CI to be green, then tag the same commit and push the tag:

```bash
git push origin main
git tag -a v0.2.1 -m "Yunshu 0.2.1" <sha>
git push origin v0.2.1
```

5. Set `main` to the next `.dev0` version.

## What the release workflow does

`.github/workflows/release.yml` runs when the tag arrives:

1. Checks that the tag matches `pyproject.toml` and that `CHANGELOG.md` has a section for it.
2. Runs lint, types, the unit tests and the console checks on an Apple Silicon runner.
3. Pins `mlx-lm`, `mlx-vlm` and `mlx-audio` to the versions in `uv.lock`, then builds the packages.
4. Installs the wheel into an empty environment, checks each extra and the installed versions, and serves a tiny model.
5. Publishes to PyPI.
6. Creates the GitHub release: a pre-release for a dev tag, a draft for any other.

If it fails before publishing, nothing was published. Delete the tag, fix the problem and tag again:

```bash
git push --delete origin v0.2.1 && git tag -d v0.2.1
```

A version that reached PyPI cannot be uploaded again. Fix it with the next version. A run that was cut off can be started
again from the Actions tab with the existing tag.

## After the release

1. Install the published package with an empty home folder: `uv tool install --python 3.13 "yunshu[vision]"`, then
   `yunshu --version` and `yunshu doctor`.
2. Read the draft GitHub release and publish it. Publishing also starts the macOS unit tests.
3. Update the Homebrew formula as [packaging/homebrew](packaging/homebrew/README.md) describes.

## Start the next cycle

Bring dependencies and upstream code up to date before new work, and merge that on its own so that a later regression
can be traced to it.

1. Run `uv lock --upgrade`, then `just lint` and `just test-unit`.
2. Run the [quality check](frontend/docs/developers/verification.mdx). A new MLX can change numbers.
3. Run `just vendor-check` and review everything that changed
   ([how](frontend/docs/developers/upstream-tracking.mdx)).
4. Record speed before and after in `docs/reports/PERF_TREND.md`.

## Release notes

Write into `## [Unreleased]` as changes land. Start with a paragraph on what users gain, then these headings in this
order. `tests/unit/test_public_docs.py` checks them.

1. `### Upgrade notes / breaking changes`: what users must change.
2. `### Highlights`: three to six short points, user benefit first.
3. `### Performance`: a table of machine, model, workload and before and after, with a link to the source.
4. `### Added`
5. `### Changed`
6. `### Fixed`
7. `### Security`

End with a link that compares the previous version. Every number names its machine and model, and slower cases are listed
too. Preview the notes before tagging:

```bash
uv run python scripts/release/notes.py 0.2.1 --output notes.md
```

## Compatibility and deprecation policy

Being before 1.0 does not excuse breaking things silently. Removing something a user relies on, or changing an API or a
default, needs an upgrade note that names the replacement. Stable settings and command options should warn for at least
one published release first, unless security or correctness requires removing them at once. Experimental settings may be
retired once decided. Python internals are not a stable API. Security fixes go to `main` and the latest release.
