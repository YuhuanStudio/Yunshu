/** Pictures the console asks of the picture model itself, put into the conversation: a change, or a second try. */
import type { Connection } from "../api";
import { t } from "../i18n/index.ts";
import { randomId } from "../secure-context.ts";
import type { Attached } from "./attached.ts";
import type { GeneratedImage } from "./generated-image.ts";
import { drawDirect, reasonOf } from "./draw-direct.ts";
import { keepImage } from "./keep-image.ts";

interface Row {
  id: string;
  role: "user" | "assistant";
  content: string;
  files?: Attached[];
  images?: GeneratedImage[];
}

export interface Painting<M extends Row> {
  connection: Connection;
  controller: { current: AbortController | null };
  mounted: { current: boolean };
  setMessages: (change: M[] | ((now: M[]) => M[])) => void;
  setLoading: (on: boolean) => void;
  setError: (message: string) => void;
  refresh: () => void;
}

const patch = <M extends Row>(
  env: Painting<M>,
  reply: string,
  id: string,
  next: Partial<GeneratedImage>,
) =>
  env.setMessages((rows) =>
    rows.map((m) =>
      m.id === reply
        ? {
            ...m,
            images: m.images?.map((i) => (i.id === id ? { ...i, ...next } : i)),
          }
        : m,
    ),
  );

export async function drawInto<M extends Row>(
  env: Painting<M>,
  reply: string,
  id: string,
  prompt: string,
  painter: string,
  source?: string,
) {
  const c = new AbortController();
  env.controller.current = c;
  env.setLoading(true);
  env.setError("");
  try {
    const made = await drawDirect({
      connection: env.connection,
      model: painter,
      prompt,
      source,
      signal: c.signal,
    });
    patch(env, reply, id, { ...made, status: "done", prompt });
    await keepImage({ id, status: "done", prompt, ...made }, painter);
  } catch (e) {
    patch(env, reply, id, {
      status: "failed",
      reason: c.signal.aborted ? t("playground.error.stopped") : reasonOf(e),
    });
  } finally {
    env.controller.current = null;
    if (env.mounted.current) env.setLoading(false);
    env.refresh();
  }
}

/** The words and the source picture as a turn, and the changed picture as its answer. */
export async function editPicture<M extends Row>(
  env: Painting<M>,
  {
    words,
    source,
    messages,
    model,
    painter,
    temperature,
    mentions,
  }: {
    /** What was named, when it was asked with "@". */
    mentions?: unknown[];
    words: string;
    source: { url: string; name: string };
    messages: M[];
    model: string;
    painter: string;
    temperature: number;
  },
) {
  const reply = randomId(),
    id = `ig_${reply}`;
  env.setMessages([
    ...messages,
    {
      id: randomId(),
      role: "user",
      content: words,
      model,
      temperature,
      at: Date.now(),
      files: [{ kind: "image", ...source, source: true }],
      ...(mentions ? { mentions } : {}),
    } as unknown as M,
    {
      id: reply,
      role: "assistant",
      content: "",
      model: painter,
      temperature,
      images: [{ id, status: "running", prompt: words, by: "edit" }],
    } as unknown as M,
  ]);
  await drawInto(env, reply, id, words, painter, source.url);
}

type Painter = { id: string; loaded: boolean } | undefined;

/**
 * A picture that was not drawn, tried again: the words go straight to the picture model, whose refusal says why.
 * Resolves false when that model is not loaded, so the person can be asked to make room.
 */
export async function redraw<M extends Row>(
  env: Painting<M>,
  messages: readonly M[],
  i: number,
  image: GeneratedImage,
  editor: Painter,
  drawer: Painter,
) {
  const source = messages[i - 1]?.files?.find((f) => f.source)?.url;
  const painter = source ? editor : drawer;
  if (!painter) return true;
  if (!painter.loaded) return false;
  const prompt = image.prompt || messages[i - 1]?.content || "";
  patch(env, messages[i].id, image.id, {
    status: "running",
    reason: undefined,
    by: source ? "edit" : "retry",
  });
  await drawInto(env, messages[i].id, image.id, prompt, painter.id, source);
  return true;
}
