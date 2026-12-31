# YunUI dependency snapshot

This is an installed package artifact, not copied component source. The console
imports public `@yuhuanowo/yunui` exports and composes their props/slots.

- Upstream repository: https://github.com/YuhuanStudio/YunUI
- Source: YunUI `main`, commit `fbb556d4` (untagged: the package says 0.3.0 and the CHANGELOG has entries under
  [Unreleased]). Release 0.3.0 is an ancestor of it. Built from a clean clone with `tsup` and packed with `pnpm pack`.
- Package version: `0.3.0`.
- Artifact: `yuhuanowo-yunui-0.3.0-fbb556d4.tgz`.
- SHA-256: `8d0b48855d77a1826215eab3407c43352e02155f52574c0df3ec751a6f386521`
- Rollback: earlier archives are removed from the tree; use git history, or the npm release 0.3.0.
- License: Apache-2.0; package metadata and upstream notices are included in the archive.

Consumer projects never carry private YunUI patches. Changes land in YunUI main
first. The console pins either a released version or, without a release, an archive
built from a YunUI main commit named in the file name.

To update: check out the YunUI commit in a clean clone, run `pnpm install --frozen-lockfile`,
`pnpm build`, then `pnpm pack --pack-destination <Yunshu>/frontend/vendor`, add the commit to the
file name, update this file, regenerate the lockfile, and run the console checks. Do not copy
individual controls into the application.
