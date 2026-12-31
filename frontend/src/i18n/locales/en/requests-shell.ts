import type zh from "../zh-TW/requests-shell.ts";
import type { Shape } from "../../types.ts";

/** The requests strings that stand outside the engine's pages too: loaded with the shell. The rest is requests.ts. */
const requests: Shape<typeof zh> = {
  "outcome.completed": "Finished",
  "outcome.cancelled": "Cancelled",
  "outcome.error": "Error",
  "recent.loadFailed": "Could not load finished requests",
  "trace.prefillProgress": "Prefill progress",
  "list.moreActions": "More actions",
  "finish.stop": "natural stop",
  "finish.end_turn": "natural stop",
  "finish.length": "length limit",
  "finish.max_tokens": "length limit",
  "finish.tool_calls": "tool call",
  "finish.tool_use": "tool call",
  "finish.function_call": "tool call",
  "finish.stop_sequence": "stop sequence",
  "finish.content_filter": "content filter",
  "finish.memory_limit": "memory limit",
  "finish.cancel": "cancelled",
  "finish.cancelled": "cancelled",
  "finish.pause_turn": "paused turn",
  "finish.refusal": "refused",
  "finish.error": "error",
  "finish.timeout": "timeout",
};
export default requests;
