# YunUI dependency snapshot

This is an installed package artifact, not copied component source. The console
imports public `@yuhuanowo/yunui` exports and composes their props/slots.

- Upstream repository: https://github.com/YuhuanStudio/YunUI
- Source: YunUI main, commit `e633171` (unreleased; user 2026-12-15: 「yunui 你自己改 反正不發版 用pin的就沒差」). Built from a clean tree with `tsup` and packed with `npm pack`. It adds the `FloatingPanel` scroll fix (e633171), the `GenerationStats` inline / live variant and the dark accent-foreground fix (`ff55c2f`) on top of v0.2.19.
- Package version: `0.2.19` (unchanged in package.json; the archive name carries the commit).
- Artifact: `yuhuanowo-yunui-0.2.19-e633171.tgz`.
- SHA-256: `5c514d61eda7d8e54bc654de61c00d4530674700ee60017d6b3cf4f7735eb635`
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
