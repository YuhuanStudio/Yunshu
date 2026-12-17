# YunUI dependency snapshot

This is an installed package artifact, not copied component source. The console
imports public `@yuhuanowo/yunui` exports and composes their props/slots.

- Upstream repository: https://github.com/YuhuanStudio/YunUI
- Source: YunUI branch `feat/console-integration`, commit `f87e737` (feat/console-integration b137042 + feat/agent-workspace dd4a5ec + feat/chat-edit-versions through ShortcutSheet) (unreleased; user 2026-12-15: 「yunui 你自己改 反正不發版 用pin的就沒差」): `feat/console-primitives` (SPEC-55: SegmentedTray, IconTile, UnitValue, LiveBar, LiveNumber, LiveSparkline, HugWidth, HeldText, StableHeight, Presence, SkeletonSwap) merged with `feat/chat-sources` `85b18a1` (ChatSources, AgentChat, AgentReply / JsonView / AgentCompare). Built from a clean tree with `tsup` and packed with `pnpm pack`.
- Package version: `0.2.19` (unchanged in package.json; the archive name carries the commit).
- Artifact: `yuhuanowo-yunui-0.2.19-f87e737.tgz`.
- SHA-256: `9bfdbfdb7103a38b0ba8524a6bf206def1f98e1386c8690e005beb72df5a161d`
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
