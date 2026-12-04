# YunUI dependency snapshot

This is an installed package artifact, not copied component source. The console
imports public `@yuhuanowo/yunui` exports and composes their props/slots.

- Upstream repository: https://github.com/YuhuanStudio/YunUI
- Source: YunUI tag `v0.2.19`, commit `facc85d6300bba164ef0b6badbb361bd469017c1` (the released commit).
- Package version: `0.2.19`.
- Artifact: `yuhuanowo-yunui-0.2.19.tgz`, the published npm tarball `@yuhuanowo/yunui@0.2.19`.
- SHA-256: `99356e0d9b839dc70e5694927a201d7380cbc22132503a64289f776b5dafa50d`
- Rollback: earlier archives are removed from the tree; use git history.
- License: Apache-2.0; package metadata and upstream notices are included in the archive.

Consumer projects never carry private YunUI patches. Changes land in YunUI main
through a PR or merge, YunUI cuts a version, and the console upgrades to that version.

The pinned archive keeps the frontend reproducible without requiring a sibling
YunUI checkout or publishing an unreleased package. To update intentionally, check
out the YunUI tag in a clean worktree, run `pnpm install --frozen-lockfile`, `pnpm build`,
then `pnpm pack --pack-destination <Yunshu>/frontend/vendor`, update this provenance,
regenerate the lockfile, and run the console checks. Do not copy individual controls
into the application.
