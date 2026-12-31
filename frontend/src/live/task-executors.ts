/** Who does the work handed over: an existing agent through the console, or one engine request for one thing. */
import { goneText } from "../default-gone.ts";
import { modelFor } from "../default-models.ts";
import { currentCards } from "../model-takes.ts";
import { cancelRequest, loadModel, requestJson, type Connection } from "../api";
import * as agentApi from "./agent-wire";
import { randomId } from "../secure-context.ts";
import { buildPayload } from "../stream";
import { postJson, postStream } from "../studio/studio-net";
import type { Executor, ExecutorIO } from "./task-bus";
import { draws, type LiveChoice, type LiveModel } from "./live-models";
import { fitOf } from "./live-fit";

/** It runs only while nothing interactive is served: the voice goes first (docs/developers/request-classes). */
export const CAN_WAIT = { "X-Yunshu-Class": "background" };

export interface WorkerWords {
  searching(query: string): string;
  drawing: string;
  tool(name: string): string;
  working: string;
  /** Why something asked for does not exist. */
  noPicture: string;
  noAnswer: string;
  nothing: string;
  noRoom(model: string): string;
  wouldUnload(model: string, others: readonly string[]): string;
  declined: string;
}

type Item = Record<string, unknown>;
const obj = (v: unknown): Item =>
  v && typeof v === "object" ? (v as Item) : {};

/**
 * The picture model, loaded. When it does not fit beside what is loaded now, the person says what may go before
 * anything is unloaded; when it does not fit at all, that is said instead of trying.
 */
async function imageModel(
  connection: Connection,
  io: ExecutorIO,
  words: WorkerWords,
): Promise<string> {
  const status = await requestJson<{
    models: (LiveModel & { id: string })[];
  }>(connection, "/yunshu/status");
  const all = status.models.filter(draws);
  const { model: chosen, gone } = modelFor(
    connection.baseUrl,
    "draw",
    all,
    currentCards(),
  );
  if (gone) throw new Error(goneText(gone));
  if (!chosen) throw new Error(words.noPicture);
  if (chosen.loaded) return chosen.id;
  const fit = await fitOf(connection, chosen.id);
  if (fit.verdict === "wont_fit") throw new Error(words.noRoom(chosen.id));
  if (
    fit.wouldEvict.length &&
    !(await io.ask({
      id: "fit",
      title: words.wouldUnload(chosen.id, fit.wouldEvict),
    }))
  )
    throw new Error(words.declined);
  io.signal.throwIfAborted();
  await loadModel(connection, chosen.id);
  return chosen.id;
}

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

/**
 * One picture: one request to `/v1/images/generations`, with the sentence handed over as the prompt. That route
 * says why it could not (the tool inside a reply only says "failed").
 */
export function pictureExecutor(
  connection: () => Connection,
  words: () => WorkerWords,
): Executor {
  return {
    async run({ task, message }, io) {
      const c = connection();
      const model = await imageModel(c, io, words());
      const id = randomId();
      let cancelling: Promise<unknown> | null = null;
      const stop = () => (cancelling = cancelRequest(c, id).catch(() => {}));
      io.signal.addEventListener("abort", stop, { once: true });
      io.progress(words().drawing);
      let answer: { data?: { b64_json?: string }[] };
      try {
        answer = await postJson(
          c,
          "/images/generations",
          {
            json: {
              model,
              prompt:
                message === task.instructions
                  ? message
                  : `${task.instructions}\n${message}`,
              response_format: "b64_json",
            },
            headers: { ...CAN_WAIT, "X-Request-Id": id },
          },
          io.signal,
        );
      } catch (e) {
        io.signal.throwIfAborted();
        const why = (e as { detail?: unknown }).detail;
        // out of memory has its own plain words; anything else keeps the engine's
        if (typeof why === "string" && /memory|for room/i.test(why))
          throw new Error(`${words().noPicture} ${words().noRoom(model)}`);
        throw new Error(
          [words().noPicture, typeof why === "string" ? why.slice(0, 300) : ""]
            .filter(Boolean)
            .join(" "),
        );
      } finally {
        io.signal.removeEventListener("abort", stop);
        await cancelling;
      }
      const images = (answer.data ?? []).flatMap((x) =>
        x.b64_json ? [`data:image/png;base64,${x.b64_json}`] : [],
      );
      if (!images.length) throw new Error(words().noPicture);
      return { text: "", images };
    },
  };
}

/**
 * One request to `/v1/responses` with the engine's own web search: the search and its answer. The engine does the
 * work; nothing here decides a next step.
 */
export function searchExecutor(
  connection: () => Connection,
  choice: () => Partial<LiveChoice>,
  words: () => WorkerWords,
): Executor {
  return {
    async run({ task, message, context }, io) {
      const chosen = choice();
      const c = connection();
      // a later message about a finished task is another single request, with what came before
      const request =
        message === task.instructions
          ? message
          : `${task.instructions}\n${task.result ? `Result so far: ${task.result.slice(0, 1000)}\n` : ""}${message}`;
      const body = buildPayload("responses", {
        model: chosen.task || chosen.think || chosen.omni || "",
        messages: [{ role: "user", content: withContext(request, context) }],
        temperature: 0.6,
        enable_thinking: false,
        webSearch: true,
      });
      // the one tool of the request is the whole point of it
      body.tool_choice = "required";
      let searched = false;
      let text = "";
      let failed = "";
      const id = randomId();
      let cancelling: Promise<unknown> | null = null;
      // the engine keeps a reply going for a client that left: it is told to stop
      const stop = () => (cancelling = cancelRequest(c, id).catch(() => {}));
      io.signal.addEventListener("abort", stop, { once: true });
      io.progress(words().working);
      try {
        await postStream(
          c,
          "/responses",
          body,
          (event) => {
            if (event.done) return;
            const data = obj(event.data);
            const item = obj(data.item);
            if (data.type === "response.output_text.delta")
              text += String(data.delta ?? "");
            else if (data.type === "response.output_item.added") {
              if (item.type === "web_search_call")
                io.progress(
                  words().searching(String(obj(item.action).query ?? "")),
                );
            } else if (data.type === "response.output_item.done") {
              if (
                item.type === "web_search_call" &&
                item.status === "completed"
              )
                searched = true;
            } else if (data.type === "response.failed" || data.type === "error")
              failed = String(
                obj(obj(data.response).error).message ??
                  obj(data.error).message ??
                  data.message ??
                  "failed",
              );
          },
          io.signal,
          { ...CAN_WAIT, "X-Request-Id": id },
        );
      } finally {
        io.signal.removeEventListener("abort", stop);
        await cancelling;
      }
      io.signal.throwIfAborted();
      if (failed) throw new Error(failed);
      // a finished request is not a finished task: what was asked for has to be there
      if (!searched || !text.trim()) throw new Error(words().noAnswer);
      return { text: text.trim() };
    },
  };
}

/**
 * An existing agent (Codex, opencode, pi and the others the console can run) in the person's project. It plans and
 * calls its own tools; what it asks to do is allowed only by the person.
 */
export function agentExecutor(
  connection: () => Connection,
  choice: () => Partial<LiveChoice>,
  words: () => WorkerWords,
  api: Pick<
    typeof agentApi,
    | "createSession"
    | "sendMessage"
    | "followSession"
    | "answerApproval"
    | "cancelSession"
  > = agentApi,
): Executor {
  return {
    async run({ task, message, context, memory }, io: ExecutorIO) {
      const c = connection();
      const chosen = choice();
      let kept = memory as { id: string; seq: number } | undefined;
      if (!kept) {
        const made = await api.createSession(c, {
          harness: chosen.harness ?? "",
          project: chosen.project ?? "",
          auto_approve_edits: false,
          ...(chosen.task ? { model: chosen.task } : {}),
        });
        kept = { id: made.id, seq: 0 };
      }
      const session = kept.id;
      const follow = new AbortController();
      let cancelled: Promise<unknown> | null = null;
      const stop = () => {
        cancelled = api.cancelSession(c, session);
        follow.abort();
      };
      if (io.signal.aborted) {
        await api.cancelSession(c, session);
        io.signal.throwIfAborted();
      }
      io.signal.addEventListener("abort", stop, { once: true });
      // all that is taken from the agent's events: what the turn said, and how it went wrong
      let seq = kept.seq;
      let said = "";
      let wrong = "";
      const asked = new Set<string>();
      let sent = false;
      // the first message says what was being talked about; later ones are the person's words
      const words_ = kept.seq ? message : withContext(message, context);
      try {
        return await new Promise((resolve, reject) => {
          // stopped only once the console has confirmed it
          io.signal.addEventListener(
            "abort",
            () =>
              void Promise.resolve(cancelled).then(
                () => reject(new DOMException("", "AbortError")),
                (e: unknown) => reject(e),
              ),
            { once: true },
          );
          let done = false;
          const onEvent = (
            event: Parameters<Parameters<typeof api.followSession>[3]>[0],
          ) => {
            if (event.seq <= seq) return;
            seq = event.seq;
            if (event.type === "user") {
              sent = true;
              said = wrong = "";
            }
            if (event.type === "text") said += String(event.delta ?? "");
            if (event.type === "error") wrong = String(event.message ?? "");
            if (event.type === "tool")
              io.progress(
                words().tool(String(event.title ?? event.name ?? "")),
              );
            if (event.type === "approval") {
              const id = String(event.id);
              if (!asked.has(id)) {
                asked.add(id);
                void io
                  .ask({
                    id,
                    title: `${task.title}: ${String(event.title ?? "")} (${chosen.project ?? ""})`,
                    detail: String(event.diff ?? event.detail ?? ""),
                  })
                  .then((allow) =>
                    api.answerApproval(
                      c,
                      session,
                      id,
                      allow ? "once" : "reject",
                    ),
                  )
                  .catch(() => {});
              }
            }
            if (event.type !== "status" || !sent) return;
            if (event.state === "idle") {
              done = true;
              if (wrong) reject(new Error(wrong));
              else if (!said.trim()) reject(new Error(words().nothing));
              else
                resolve({
                  text: said.trim(),
                  memory: { id: session, seq },
                });
            }
            if (
              event.state === "error" ||
              event.state === "closed" ||
              event.state === "cancelled"
            ) {
              done = true;
              reject(new Error(wrong || String(event.state)));
            }
          };
          // a stream that ends early is taken up again where it stopped
          const listen = async () => {
            for (let tries = 0; !done && !follow.signal.aborted;) {
              const from = seq;
              try {
                await api.followSession(
                  c,
                  session,
                  from,
                  onEvent,
                  follow.signal,
                );
              } catch (e) {
                if (follow.signal.aborted) return;
                if (tries >= 4) return reject(e);
              }
              if (done || follow.signal.aborted) return;
              tries = seq > from ? 0 : tries + 1;
              if (tries > 5) return reject(new Error("stream ended"));
              await new Promise((wait) => setTimeout(wait, 500 * (tries + 1)));
            }
          };
          void listen();
          api.sendMessage(c, session, words_).catch(reject);
        });
      } finally {
        io.signal.removeEventListener("abort", stop);
        follow.abort();
      }
    },
  };
}
