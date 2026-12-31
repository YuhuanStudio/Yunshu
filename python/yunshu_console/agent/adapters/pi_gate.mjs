// Yunshu approval gate for pi (https://github.com/badlogic/pi-mono), loaded with `pi --extension`.
//
// pi asks nothing before a tool runs. This extension puts every file write, file edit and shell command behind a
// dialog; in RPC mode `ctx.ui.select` becomes an `extension_ui_request`, which pi-acp turns into an ACP permission
// request that the console answers from any device. The console keeps "allow edits this session" itself.
//   YS_PI_MODE=plan     the session starts in plan mode; `/yunshu-mode plan|build` changes it between messages
// In plan mode the model is offered only the reading tools, and any other call is blocked without asking.
// The title carries a JSON payload after the marker so the console can show what is being approved.
const MARKER = "YS_APPROVAL ";
const GATED = { write: "edit", edit: "edit", bash: "shell" };
const READING = ["read", "grep", "find", "ls"];

export default function (pi) {
  let plan = process.env.YS_PI_MODE === "plan";
  let building = null; // the tools build mode had, to give back
  const offer = () => {
    if (plan) {
      building ??= pi.getActiveTools();
      pi.setActiveTools(READING);
    } else if (building) {
      pi.setActiveTools(building);
      building = null;
    }
  };
  pi.on("session_start", () => offer());
  pi.registerCommand("yunshu-mode", {
    description: "Switch between build and plan (used by the Yunshu console)",
    handler: async (args, ctx) => {
      plan = String(args).trim() !== "build";
      offer();
      ctx.ui.notify(`YS_MODE ${plan ? "plan" : "build"}`);
    },
  });
  pi.on("tool_call", async (event, ctx) => {
    if (plan && !READING.includes(event.toolName))
      return { block: true, reason: "Plan mode: only reading is allowed. Describe the change instead of making it." };
    // whatever is not a reading tool is asked about, an MCP server's tools included
    if (READING.includes(event.toolName)) return undefined;
    const kind = GATED[event.toolName] ?? "other";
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
    if (choice !== "once" && choice !== "always") return { block: true, reason: "Rejected by the user" };
    return undefined;
  });
}
