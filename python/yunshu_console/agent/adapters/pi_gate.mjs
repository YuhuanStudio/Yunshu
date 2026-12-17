// Yunshu approval gate for pi (https://github.com/badlogic/pi-mono), loaded with `pi --extension`.
//
// pi asks nothing before a tool runs. This extension puts every file write, file edit and shell command behind a
// dialog; in RPC mode `ctx.ui.select` becomes an `extension_ui_request` the console answers from any device.
// The title carries a JSON payload after the marker so the console can show what is being approved.
//   YS_PI_AUTO_EDITS=1  edits and writes go through without asking (shell commands always ask)
const MARKER = "YS_APPROVAL ";
const GATED = { write: "edit", edit: "edit", bash: "shell" };

export default function (pi) {
  const always = new Set();
  const autoEdits = process.env.YS_PI_AUTO_EDITS === "1";
  pi.on("tool_call", async (event, ctx) => {
    const kind = GATED[event.toolName];
    if (!kind) return undefined;
    if (kind === "edit" && (autoEdits || always.has("edit"))) return undefined;
    if (!ctx.hasUI) return { block: true, reason: "approval needs a UI and none is attached" };
    const input = event.input ?? {};
    const payload = {
      kind,
      tool: event.toolName,
      toolCallId: event.toolCallId ?? null,
      file: input.path ?? input.file_path ?? input.filePath ?? null,
      command: input.command ?? null,
      input,
    };
    const choice = await ctx.ui.select(MARKER + JSON.stringify(payload), ["once", "always", "reject"]);
    if (choice === "always" && kind === "edit") always.add("edit");
    if (choice !== "once" && choice !== "always") return { block: true, reason: "Rejected by the user" };
    return undefined;
  });
}
