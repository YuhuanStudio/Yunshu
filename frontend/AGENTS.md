<!-- yunui:managed:start -->
## Use YunUI

For requests to build with YunUI, read `.agents/skills/yunui/SKILL.md` before writing UI.
Import and compose the installed components; use the catalogue and packaged
recipes identified in `.yunui/context.json`. Run `yunui doctor --strict`
and repair setup failures instead of approximating the design with new controls.
User instructions and this project's existing constraints take precedence.
<!-- yunui:managed:end -->

## Bundle budget

A frontend change reports the per-route check-bundle numbers (Node 22, pako, from `pnpm test`) in its commit message or PR. The budget never moves; growth is fixed by splitting or lazy-loading with no first-paint change.
