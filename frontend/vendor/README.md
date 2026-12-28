# YunUI dependency snapshot

This is an installed package artifact, not copied component source. The console
imports public `@yuhuanowo/yunui` exports and composes their props/slots.

- Upstream repository: https://github.com/YuhuanStudio/YunUI
- Source: YunUI `main`, commit `8986a47e` (untagged: the package says 0.2.21 and the CHANGELOG has entries under [Unreleased]). The earlier pin `22841b03` is an ancestor of it. Built from a clean tree with `tsup` and packed with `pnpm pack`.
- Package version: `0.2.21`.
- Artifact: `yuhuanowo-yunui-0.2.21-8986a47e.tgz`.
- SHA-256: `70f3f2d57abde40dc037914da1bd3da0591844c578295e2d13cc6ad0f6bbcabb`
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
