<!-- yunui:managed:start -->
## Use YunUI

For requests to build with YunUI, read `.claude/skills/yunui/SKILL.md` before writing UI.
Import and compose the installed components; use the catalogue and packaged
recipes identified in `.yunui/context.json`. Run `yunui doctor --strict`
and repair setup failures instead of approximating the design with new controls.
User instructions and this project's existing constraints take precedence.
<!-- yunui:managed:end -->

## Running the browser suite on the shared Mac

Run a full Playwright suite (or `scripts/browser-shards.mjs`) through `scripts/dev/cpu-heavy` from the repository root, never bare:

```
scripts/dev/cpu-heavy --label console-suite -- node frontend/scripts/browser-shards.mjs 3     # (from frontend/: pnpm exec playwright test also works)
```

It runs the suite as two passes. The `rest` pass (everything except `browser/timing-specs.ts`) starts at once at background QoS, so it never delays a GPU
timing job. The `timing` pass (frame counts, layout stability, live motion, real-load replay: they record too few frames on E-cores, 171-175 against 300
required) runs afterwards at normal priority as a quiet gpuq job (1 GB, `--priority` default 5, `--timing-timeout-min` default 30) that takes a turn between GPU
timing jobs and never overlaps one; `cpu-heavy` waits for it (if gpuq is unreachable it waits for a gap: exit 75 after `--max-wait-min`, default 240). `PLAYWRIGHT_PASS=rest|timing` selects a pass by hand. A new spec that asserts frames, motion, layout shift or a time budget
goes into `browser/timing-specs.ts` (`tests/timing-specs.test.ts` checks the list); a mixed spec stays out, split it instead.
To run ONE pass by hand, set it in the environment of the wrapper's own command, not by prefixing the command: `PLAYWRIGHT_PASS=timing scripts/dev/cpu-heavy -- npx playwright test ...`
(or `-- env PLAYWRIGHT_PASS=timing npx playwright test ...`); a pass you chose is honoured and runs alone (`timing` only as the gpuq timing job, `rest` only at background
QoS); any other value is refused. Never rely on the wrapper to run both when you already set one.
