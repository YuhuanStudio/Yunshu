# YunUI dependency snapshot

This is an installed package artifact, not copied component source. The console
imports public `@yuhuanowo/yunui` exports and composes their props/slots.

- Upstream repository: https://github.com/YuhuanStudio/YunUI
- Source: YunUI `main`, commit `e0cd1d18` (untagged: the package says 0.2.21 and the CHANGELOG has entries under [Unreleased]). The earlier pin `8986a47e` is an ancestor of it. Built from a clean tree with `tsup` and packed with `pnpm pack`.
- Package version: `0.2.21`.
- Artifact: `yuhuanowo-yunui-0.2.21-e0cd1d18.tgz`.
- SHA-256: `0c6a37f2f9b76a65e71a1f3c1b083e2eb86e36ae47ff3e702e2dbef2342488cf`
- Rollback: earlier archives are removed from the tree; use git history.
- License: Apache-2.0; package metadata and upstream notices are included in the archive.

Consumer projects never carry private YunUI patches. Changes land in YunUI main
first. The console pins either a released version or, without a release (user 2026-12-15), an archive built from a
YunUI main commit named in the file name.

The pinned archive keeps the frontend reproducible without requiring a sibling
YunUI checkout or publishing an unreleased package. To update intentionally, check
out the YunUI tag in a clean worktree, run `pnpm install --frozen-lockfile`, `pnpm build`,
then `pnpm pack --pack-destination <Yunshu>/frontend/vendor`, update this provenance,
regenerate the lockfile, and run the console checks. Do not copy individual controls
into the application.
