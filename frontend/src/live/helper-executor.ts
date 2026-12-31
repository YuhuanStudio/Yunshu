/** A local model as the helper for a hard question, and what every task's request shares. No React, no views. */
import { cancelRequest, requestJson, type Connection } from "../api.ts";
import type { LiveChoice } from "./live-models.ts";
import type { Executor } from "./task-bus.ts";
import type { WorkerWords } from "./task-executors.ts";

/** It runs only while nothing interactive is served: the voice goes first (docs/developers/request-classes). */
export const CAN_WAIT = { "X-Yunshu-Class": "background" };

/** What was said before, for the other side to understand what is meant; short, and no tool logs. */
export const CONTEXT_CHARS = 2000;
export const withContext = (
  request: string,
  context: readonly { role: string; text: string }[],
) => {
  const said = context
    .map((x) => `${x.role}: ${x.text}`)
    .join("\n")
    .slice(-CONTEXT_CHARS);
  return said
    ? `${request}\n\nRecent conversation, for reference only:\n${said}`
    : request;
};

/** One request to a local model for a hard question: it gets the whole request, and its answer is the result. */
export function helperExecutor(
  connection: () => Connection,
  choice: () => Partial<LiveChoice>,
  words: () => WorkerWords,
): Executor {
  return {
    async run({ task, message, context }, io) {
      const c = connection();
      const request =
        message === task.instructions
          ? message
          : `${task.instructions}\n${task.result ? `Result so far: ${task.result.slice(0, 1000)}\n` : ""}${message}`;
      const id = `live-helper-${task.id}-${Date.now().toString(36)}`;
      let cancelling: Promise<unknown> | null = null;
      // the engine keeps a reply going for a client that left: it is told to stop
      const stop = () => (cancelling = cancelRequest(c, id).catch(() => {}));
      io.signal.addEventListener("abort", stop, { once: true });
      io.progress(words().working);
      try {
        const answer = await requestJson<{
          choices?: { message?: { content?: string } }[];
        }>(c, "/chat/completions", {
          method: "POST",
          body: {
            model: choice().helper,
            messages: [
              { role: "user", content: withContext(request, context) },
            ],
          },
          headers: { ...CAN_WAIT, "X-Request-Id": id },
          signal: io.signal,
          // a hard question thinks for minutes; the task's stop ends it sooner
          timeoutMs: 600_000,
        });
        const text = answer.choices?.[0]?.message?.content?.trim() ?? "";
        if (!text) throw new Error(words().noAnswer);
        return { text, memory: text };
      } finally {
        io.signal.removeEventListener("abort", stop);
        await cancelling;
      }
    },
  };
}
