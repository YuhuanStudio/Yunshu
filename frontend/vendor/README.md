# YunUI dependency snapshot

This is an installed package artifact, not copied component source. The console
imports public `@yuhuanowo/yunui` exports and composes their props/slots.

- Upstream repository: https://github.com/YuhuanStudio/YunUI
- Source checkout commit: `4781bb5` on YunUI branch `console3-models` (unreleased), on top of `arc` `a8ad8da`: adds `ModelEntity` (the model name + id + icon block) and `ModelMultiSelect` (the multi-value `ModelSelect`); floating alerts (`Banner floating`, `AlertStack`, `.float-bar`, `NotificationItem count`) and NavTabs hover as colour only, the language picker as its own entry (`/language`), the model pickers as their own entry (`/pickers`, no longer in `/ai`); both model pickers redesigned as search-first portal popovers; `.heading-entity` for the ModelEntity header; `getModelIconPath` / `getDeveloperIdFromBaseModel` developer icons; `EmptyValue`; the model pickers are combobox-style (check-mark rows, filters in one funnel menu, popover below with a bounded height).
- Package version: `0.2.18` (publication remains on hold).
- Artifact: `yuhuanowo-yunui-0.2.18-console5f.tgz`
- SHA-256: `4ee00722a41cabe91eeffac77f8f5046bef59894f84c057e952802fda0225501`
- License: Apache-2.0; package metadata and upstream notices are included in the archive.

The pinned archive keeps the frontend reproducible without requiring a sibling
YunUI checkout or publishing an unreleased package. To update intentionally, build
YunUI, run `pnpm pack --pack-destination <Yunshu>/frontend/vendor`, update this
provenance, then regenerate the lockfile and run the console checks. Do not copy
individual controls into the application.
