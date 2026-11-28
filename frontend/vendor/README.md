# YunUI dependency snapshot

This is an installed package artifact, not copied component source. The console
imports public `@yuhuanowo/yunui` exports and composes their props/slots.

- Upstream repository: https://github.com/YuhuanStudio/YunUI
- Source checkout commit: `9e2d5ef` on YunUI branch `console3-models` (unreleased), on top of `arc` `a8ad8da`: adds `ModelEntity` (the model name + id + icon block) and `ModelMultiSelect` (the multi-value `ModelSelect`, in ModelSelect's original look with a check mark on the selected row, the filters behind a funnel button and the panel opening below); `getModelIconPath` / `getDeveloperIdFromBaseModel` developer icons; `EmptyValue`; the `/pickers`, `/model`, `/model-card` and `/language` entries; lobe icons 2.11.0. The console line's visual changes to YunUI (picker redesign, toast restyle, NavTabs hover, ModelEntity sizes, floating Banner / AlertStack / float-bar) are reverted.
- Package version: `0.2.18` (publication remains on hold).
- Artifact: `yuhuanowo-yunui-0.2.18-console7d.tgz`
- SHA-256: `1e2c3f8d3c2d8cb3bd2acb8c07b9b686e8a9e9230941f49e60f05a23431b0c85`
- License: Apache-2.0; package metadata and upstream notices are included in the archive.

The pinned archive keeps the frontend reproducible without requiring a sibling
YunUI checkout or publishing an unreleased package. To update intentionally, build
YunUI, run `pnpm pack --pack-destination <Yunshu>/frontend/vendor`, update this
provenance, then regenerate the lockfile and run the console checks. Do not copy
individual controls into the application.
