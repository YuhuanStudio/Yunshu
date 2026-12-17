# YunUI adoption audit of the console (SPEC-55)

Generated from `frontend/src` on the branch `feat/console-all-yunui`. Columns: lines, distinct YunUI exports imported, long `className` strings (90+ characters), inline `style={{}}` objects, and what the file renders against YunUI.

Result of `yunui audit --strict`: passes, no visual candidates flagged. `Playground.tsx` and `chat/` are out of scope (another line, branch `feat/playground-yunui`).

| File | Lines | YunUI exports | Long class | Inline style | Verdict |
|---|---:|---:|---:|---:|---|
| `AlertCapsule.tsx` | 339 | 7 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `AlertLayer.tsx` | 340 | 2 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `AnalyticsPanels.tsx` | 199 | 5 | 0 | 4 | Built from YunUI exports; local markup is layout only. |
| `ApiAccess.tsx` | 150 | 7 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ApiCatalog.tsx` | 237 | 16 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `App.tsx` | 1315 | 19 | 3 | 1 | Built from YunUI exports; local markup is layout only. |
| `ArchiveControls.tsx` | 95 | 2 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `BrandMark.tsx` | 22 | 0 | 0 | 0 | The YuhuanStudio logo image: host content, not a reusable control. Stays. |
| `ByteValue.tsx` | 14 | 1 | 0 | 0 | Maps bytes to YunUI `UnitValue` (added to YunUI in this line); `splitBytes` stays as a pure formatter. |
| `Cache.tsx` | 610 | 19 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `CacheLifecyclePanel.tsx` | 173 | 1 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ConfigView.tsx` | 795 | 22 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `Dashboard.tsx` | 1382 | 33 | 2 | 1 | Built from YunUI exports; local markup is layout only. |
| `Diagnostics.tsx` | 990 | 19 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `Docs.tsx` | 251 | 2 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `Downloads.tsx` | 561 | 19 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `EngineSwitcher.tsx` | 156 | 2 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `FitPanel.tsx` | 124 | 1 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `FooterStatus.tsx` | 343 | 6 | 1 | 2 | Built from YunUI exports; local markup is layout only. |
| `HostPanel.tsx` | 344 | 8 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `HubSearch.tsx` | 108 | 3 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `Keys.tsx` | 860 | 34 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `LanguageSwitch.tsx` | 40 | 1 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `LatencyDistribution.tsx` | 199 | 12 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `LazyCodeBlock.tsx` | 25 | 0 | 0 | 0 | React.lazy wrapper around the YunUI CodeBlock chunk. Stays. |
| `LazyModelPicker.tsx` | 49 | 0 | 0 | 0 | React.lazy wrapper around YunUI ModelPicker/ModelMultiPicker. Stays (code splitting). |
| `LiveNumber.tsx` | 31 | 1 | 0 | 0 | Thin wrapper: YunUI `LiveNumber` with the console locale and number format mapped in. |
| `LivePill.tsx` | 44 | 2 | 1 | 0 | Built from YunUI exports; local markup is layout only. |
| `LocalInventory.tsx` | 157 | 4 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `LocalModelIcon.tsx` | 110 | 2 | 1 | 2 | Built from YunUI exports; local markup is layout only. |
| `Logs.tsx` | 693 | 8 | 2 | 0 | Built from YunUI exports; local markup is layout only. |
| `MemoryLedger.tsx` | 429 | 12 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelActions.tsx` | 402 | 6 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelCards.tsx` | 59 | 3 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelCompare.tsx` | 170 | 6 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelDetail.tsx` | 414 | 6 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelFacts.tsx` | 284 | 4 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelLeaseSettings.tsx` | 105 | 7 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelManagement.tsx` | 324 | 15 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelModalities.tsx` | 71 | 0 | 0 | 0 | Modality glyph row (inputs, arrow, outputs). Proposal: a YunUI `ModalityFlow` (host passes {key, label, icon} lists). Not built: it is a model-domain appearance and YunUI AGENTS.md requires owner review of new model/AI appearances first. |
| `ModelName.tsx` | 104 | 1 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelPicker.tsx` | 195 | 7 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelProfile.tsx` | 463 | 4 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelRail.tsx` | 100 | 1 | 1 | 1 | Built from YunUI exports; local markup is layout only. |
| `ModelRowTools.tsx` | 46 | 2 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelSections.tsx` | 837 | 11 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelSize.tsx` | 21 | 0 | 0 | 0 | Product text (GB or an explained unknown); the unknown glyph is plain text with a tooltip. Stays (data mapping). |
| `Models.tsx` | 868 | 21 | 2 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelsActivity.tsx` | 365 | 4 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ModelsChart.tsx` | 112 | 3 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `NotificationCenter.tsx` | 142 | 7 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ObservePanel.tsx` | 232 | 11 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `OcrDialog.tsx` | 186 | 8 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `OverviewParts.tsx` | 467 | 10 | 1 | 0 | Built from YunUI exports; local markup is layout only. |
| `PageBoundary.tsx` | 81 | 1 | 1 | 0 | Built from YunUI exports; local markup is layout only. |
| `PageHead.tsx` | 113 | 6 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `Playground.tsx` | 2601 | 43 | 1 | 0 | Built from YunUI exports; local markup is layout only. |
| `PlaygroundLibrary.tsx` | 372 | 11 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `PrefillBar.tsx` | 89 | 1 | 0 | 0 | Data mapping (prefillSplit + i18n) onto YunUI `LiveBar`. |
| `PreparePanel.tsx` | 170 | 3 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `Qa.tsx` | 891 | 17 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `QaLine.tsx` | 49 | 1 | 0 | 0 | Maps one QA series onto YunUI `SparklineTip` (hover or arrow keys read a run; the range printed above and below). The old hand-drawn SVG is deleted. |
| `RealtimeHealth.tsx` | 104 | 4 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `Reasoned.tsx` | 59 | 4 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `RequestParts.tsx` | 98 | 0 | 1 | 0 | Units text + model filter using YunUI ModelMultiPicker; the CSS override on the trigger is a styling gap. Remaining. |
| `RequestRowMenu.tsx` | 43 | 5 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `RequestStages.tsx` | 14 | 0 | 0 | 0 | Composition of three local request views; no UI of its own. Stays. |
| `RequestTimeline.tsx` | 183 | 1 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `RequestTrace.tsx` | 285 | 2 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `RequestTraceViews.tsx` | 226 | 1 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `RequestWaterfall.tsx` | 208 | 1 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `Requests.tsx` | 1626 | 32 | 2 | 0 | Built from YunUI exports; local markup is layout only. |
| `SearchProviders.tsx` | 295 | 6 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `SegmentedTray.tsx` | 5 | 0 | 0 | 0 | One-line re-export of YunUI `SegmentedTray` (added to YunUI in this line), kept only because Playground.tsx (other line) still imports it; delete once that branch lands. |
| `Service.tsx` | 580 | 9 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `Settings.tsx` | 269 | 10 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `Shortcuts.tsx` | 79 | 5 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `SparkTip.tsx` | 18 | 2 | 0 | 0 | Thin re-export of YunUI SparklineTip. Stays. |
| `SpeculationDetail.tsx` | 137 | 0 | 0 | 1 | Speculative-decoding detail view: product data presentation. Stays. |
| `SpeculationPanel.tsx` | 221 | 6 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `StatusDot.tsx` | 51 | 4 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `StatusIslandContent.tsx` | 495 | 13 | 1 | 0 | Built from YunUI exports; local markup is layout only. |
| `Studio.tsx` | 79 | 1 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `SupportBundlePreview.tsx` | 83 | 2 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `TokenConfidencePanel.tsx` | 54 | 3 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `ToolsTester.tsx` | 550 | 9 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `charts/ConsoleChart.tsx` | 33 | 2 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `charts/ConsoleColumns.tsx` | 6 | 2 | 0 | 0 | Thin re-export of YunUI ColumnChart. Stays. |
| `charts/SparkTip.tsx` | 6 | 2 | 0 | 0 | Thin re-export of YunUI SparklineTip. Stays. |
| `chat/ChatSurface.tsx` | 163 | 5 | 3 | 0 | Built from YunUI exports; local markup is layout only. |
| `chat/model-items.tsx` | 81 | 2 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `docs/ApiReference.tsx` | 170 | 7 | 1 | 0 | Built from YunUI exports; local markup is layout only. |
| `docs/AskAI.tsx` | 435 | 9 | 1 | 0 | Built from YunUI exports; local markup is layout only. |
| `docs/DocLink.tsx` | 28 | 0 | 0 | 0 | Docs-site router link wrapper (react-router); no YunUI equivalent needed (adapter Link covers app links). Stays. |
| `docs/DocsNav.tsx` | 207 | 2 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `docs/DocsToc.tsx` | 136 | 4 | 0 | 1 | Built from YunUI exports; local markup is layout only. |
| `docs/Mermaid.tsx` | 54 | 0 | 0 | 0 | Docs-site diagram renderer; YunUI has `MermaidDiagram` (content). Candidate to replace; the docs site wrapper adds the theme + fumadocs fence. Remaining. |
| `docs/PageActions.tsx` | 55 | 1 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `docs/mdx-components.tsx` | 173 | 1 | 1 | 0 | Built from YunUI exports; local markup is layout only. |
| `docs/provider.tsx` | 68 | 0 | 0 | 0 | Docs-site context provider (fumadocs/search). Stays (host wiring). |
| `error-note.tsx` | 75 | 1 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `loading-clock.tsx` | 38 | 0 | 0 | 0 | Timer state + a muted number span; no reusable control. Stays. |
| `main.tsx` | 39 | 0 | 0 | 0 | App entry (providers, router). Stays. |
| `signals.tsx` | 338 | 1 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `studio/ImageSection.tsx` | 378 | 12 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `studio/ReadSection.tsx` | 133 | 2 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `studio/SearchSection.tsx` | 103 | 4 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `studio/SpeechSection.tsx` | 303 | 11 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `studio/TranscribeSection.tsx` | 226 | 5 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `studio/VideoSection.tsx` | 255 | 8 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `studio/VoiceClone.tsx` | 140 | 10 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `studio/VoiceSection.tsx` | 229 | 3 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `studio/studio-audio.tsx` | 214 | 2 | 1 | 1 | Built from YunUI exports; local markup is layout only. |
| `studio/studio-parts.tsx` | 447 | 6 | 0 | 0 | Built from YunUI exports; local markup is layout only. |
| `table-parts.tsx` | 100 | 0 | 0 | 0 | `Hanging` (primary figure + hanging sub-label) remains (console table detail); `EntityIcon` was replaced by YunUI `IconTile` (added in this line). |
| `ui.tsx` | 433 | 8 | 0 | 2 | `SectionCard` header tile is YunUI `IconTile`; the card itself is YunUI `Card`. |

## Local CSS that re-implements YunUI tokens or components (`src/styles.css`, 705 lines; `src/docs/fumadocs.css`, 74 lines)

| Rule | What it is | Verdict |
|---|---|---|
| `--tray-track`, `--tray-selected`, `--tray-selected-ring` (light + dark) | Tray colours for `SegmentedTray`; YunUI `TabsList indicator` already reads them | MOVED into YunUI with the new `SegmentedTray` (styles/yunui.css); the local copy is deleted |
| `.shell-bar .bar-pill`, `.card.bar-pill`, `.bar-pill-icon` | Sizes the top-bar pills over YunUI `.card` | Remains: layout of the console shell bar (no YunUI shell-bar component) |
| `.yunui-stat-value`, `.yunui-stat-sub`, `[data-yunui-density=compact] ...` overrides | Re-tunes YunUI StatCard text sizes | Remains: host density choice through YunUI's own hooks |
| `[data-yunui="column-chart"]:focus-visible` | Focus ring for chart keyboard reading (YunUI sets the outline inline) | Remains: needs `!important`; candidate for a YunUI chart prop |
| `.live-row`, `.live-slot`, `.live-appear`, `@keyframes live-*` | Row enter/leave choreography for live lists (the `.live-presence` rules moved to YunUI `Presence`, which uses `motion-enter` / `motion-exit`) | Remains: list choreography with `flip.ts`, `linger.ts`, `coalesce-core.ts`, `axis-core.ts` (row-level, not yet general) |
| `.skip-link`, `.safe-*`, `.shell-column`, `[data-testid=page-scroll]` | Skip link, safe-area helpers, shell scroll column | Remains: host shell |
| `docs/fumadocs.css` | Maps fumadocs tokens onto YunUI tokens | Remains: host wiring for the docs section |

## Summary (rounds 1 and 2)

Replaced by an existing YunUI export: `StackRow` -> `SettingRow` (14 uses), `NoValue` -> `EmptyValue` (5 uses), `QaLine`'s hand-drawn SVG -> `SparklineTip`.

Added to YunUI (branch `feat/console-primitives`, final pin `f87e737`, which merges `feat/chat-sources` `25c759e`), each with tests and docs pages in en / zh-TW / zh-CN:
- Round 1: `SegmentedTray` (18 call sites), `IconTile`, `UnitValue`; `SettingRow` caps a stacked control.
- Round 2: `LiveBar`, `LiveNumber`, `LiveSparkline`, `HugWidth`, `HeldText`, `StableHeight`, `Presence`, `SkeletonSwap`, and the live-motion cores they share (`ticker`, `reducedMotion`, `BurstGovernor`, `WidthRatchet`, `Readout`, `BarModel`, `sparkGeometry`). The cores' tests moved with them (vitest).
- The local `PrefillBar` and `LiveNumber` stay as data mappings onto `LiveBar` / `LiveNumber`.

### Design language notes (what each follows and what changed from the console original)

| Component | Follows | Changed from the console |
|---|---|---|
| SegmentedTray | `Tabs` + sliding indicator, `--tray-*` tokens (now in `styles/yunui.css`) | none visually; `aria-controls` no longer points at panels that are not rendered (axe `aria-valid-attr-value`, found by YunUI's own axe sweep; the console version had the same defect) |
| IconTile | `bg-muted` / `--bg-elevated`, `rounded-lg`, 36 / 28 px | none |
| UnitValue | muted `text-xs` unit after `tabular-nums` figure | none |
| LiveBar | `SegmentedBar`: `bg-muted` pill track, tone roles, 8 px default | track was `--bg-elevated`, default height 4 px (the console still passes its own height), tone `neutral` default became `accent` |
| LiveSparkline | `Sparkline`: tone roles, 1.25 stroke, 8% to 0% area wash | stroke 1.5 -> 1.25, wash 28% -> 8%, default tone `neutral` -> `accent`; the linear time slide stays (real time, not an easing) |
| LiveNumber, HugWidth, HeldText, StableHeight | no appearance of their own (tabular digits, inline box) | the number format is a prop (`format`, `locale`, `emptyText`), no i18n binding |
| Presence | system `motion-enter` / `motion-exit` (`--dur-base`, `--dur-instant`, `--ease-out`, `--ease-in`) | the console's own `live-presence` keyframes and `--live-ms` are gone |
| SkeletonSwap | YunUI `Skeleton` + `motion-enter` / `motion-exit` | same |

Visual checks: each new component's docs page was captured in light, dark and true-black next to its nearest sibling (`/Volumes/P5Plus/yunshu-build/codex-s55-shots/yunui-docs`), and `site/visual/axe.mjs` ran on all eleven new pages: zero violations after the `SegmentedTray` fix.

### Proposals (not built, with reasons)

- `ModelModalities` -> YunUI `ModalityFlow` (host passes `{ key, label, icon }` input and output lists; draws the glyph groups and an arrow, named for assistive tech). Not built: YunUI `AGENTS.md` makes every new model / AI appearance subject to owner review first. Needs an approved draft.
- The top bar pills (`bar-pill`, `bar-pill-icon`, about ten sites in `App.tsx`, `FooterStatus.tsx`, `LivePill.tsx`) -> a YunUI `Button variant="floating"` (bordered, elevated, `rounded-full`, `h-9` to match `Button`, `size="icon"` square) so the shell needs no `.card.bar-pill` overrides on top of `Button`. Not built: AGENTS.md lists navigation, account, language and footer appearances as owner-reviewed, and it changes the core `Button`. The console's 38 px pills would become 36 px and its custom shadow would become the system shadow token; that is a visible design change.
- Row choreography (`flip.ts`, `linger.ts`, `coalesce-core.ts`, `axis-core.ts`, `.live-row` CSS): request-list specific for now; candidate for a YunUI list-motion component once a second consumer exists.

### Remains in the console, with reasons

`BrandMark`, `ModelSize`, `RequestStages`, `RequestParts`, `SpeculationDetail`, `loading-clock`, `LazyModelPicker`, `LazyCodeBlock`, docs host wiring (product content, lazy wrappers or host state); `docs/Mermaid` (docs wrapper over YunUI `MermaidDiagram` with the fumadocs fence); `Hanging` in `table-parts` (console table detail). `Playground.tsx` and `chat/` belong to `feat/playground-yunui`; `src/SegmentedTray.tsx` is a one-line re-export kept for `Playground.tsx`.
