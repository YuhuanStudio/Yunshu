# YunUI dependency snapshot

This is an installed package artifact, not copied component source. The console
imports public `@yuhuanowo/yunui` exports and composes their props/slots.

- Upstream repository: https://github.com/YuhuanStudio/YunUI
- Source: YunUI `main`, commit `22841b03` (untagged: the package says 0.2.21 and the CHANGELOG has entries under [Unreleased]). Every commit the earlier pin `4f81176` carried (`f87e737`, `b137042`, `dd4a5ec`, `85b18a1`, and `4f81176` itself) is an ancestor of it. Built from a clean tree with `tsup` and packed with `pnpm pack`.
- Package version: `0.2.21`.
- Artifact: `yuhuanowo-yunui-0.2.21-22841b03.tgz`.
- SHA-256: `65473fcc88591f9fd5411c0d05c5532f2d6039d779bef276076f2e014a70c398`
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
