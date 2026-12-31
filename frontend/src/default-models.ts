/**
 * The model each task starts with: one list of tasks and one resolver for the whole console.
 * Order: what the person picked in that very place, else the task's default. A default is always one named model: the
 * person's choice, else the first model that can do the task, a loaded one before one that would have to be loaded,
 * written down the first time it is needed. Nothing else
 * stands in for a model that is gone. Whether a model can do a task is what the engine states (model-takes.ts).
 * No React here; kept in this browser per service address.
 */
import { serves, takes, type ModelRow, type ModelSays } from "./model-takes.ts";

export const TASK_GROUPS = {
  chat: ["chat", "agent", "title", "translate"],
  pictures: ["draw", "edit", "video", "icon"],
  sound: ["speak", "transcribe"],
  files: ["ocr", "embed", "rerank", "search"],
} as const;
export type TaskGroup = keyof typeof TASK_GROUPS;
export type Task = (typeof TASK_GROUPS)[TaskGroup][number];
export const TASKS: readonly Task[] = Object.values(TASK_GROUPS).flat();

type Cards = ReadonlyMap<string, ModelSays>;

/** A drafter or an encoder is part of another model: it is never chosen on its own. */
const whole = (m: ModelRow) => m.kind !== "drafter" && m.kind !== "encoder";

/** Whether the model answers a chat. An engine whose cards carry no endpoints is asked by its kind. */
export const canChat = (m: ModelRow, card?: ModelSays) =>
  whole(m) &&
  (card?.endpoints
    ? card.endpoints.includes("/v1/chat/completions")
    : /llm|vlm|batched|omni/i.test(m.kind));

const CAN: Record<Task, (m: ModelRow, card?: ModelSays) => boolean> = {
  chat: canChat,
  agent: (m, card) => canChat(m, card) && card?.tools !== false,
  title: canChat,
  translate: canChat,
  search: canChat,
  draw: (m, card) => serves(m, "draw", card),
  icon: (m, card) => serves(m, "draw", card),
  edit: (m, card) => serves(m, "edit", card),
  video: (m, card) => serves(m, "video", card),
  speak: (m, card) => serves(m, "speak", card),
  transcribe: (m, card) => serves(m, "transcribe", card),
  ocr: (m, card) => serves(m, "read", card),
  embed: (m, card) => serves(m, "embed", card),
  rerank: (m, card) => serves(m, "rerank", card),
};

/** A task that starts with another's model rather than the first that can. */
const STARTS_WITH: Partial<Record<Task, Task>> = {
  title: "chat",
  icon: "draw",
};

/** The models that can do the task, in the engine's order: the first of them is the plain starting default. */
export function candidates<M extends ModelRow>(
  task: Task,
  models: readonly M[],
  says: Cards,
): M[] {
  // reading: a model made for it before one that merely sees
  const sees = (m: M) =>
    task === "ocr" && takes(m, "video", says.get(m.id)) ? 1 : 0;
  return models
    .filter((m) => CAN[task](m, says.get(m.id)))
    .sort((a, b) => sees(a) - sees(b));
}

export interface Resolved<M> {
  model?: M;
  /** The named default is not here or cannot do this: nothing takes its place. */
  gone?: string;
}

export function resolveModel<M extends ModelRow>(
  task: Task,
  models: readonly M[],
  says: Cards,
  {
    here,
    saved,
  }: {
    /** Picked in this very place. */
    here?: string;
    /** The task's default. */
    saved?: string;
  } = {},
): Resolved<M> {
  const list = candidates(task, models, says);
  const find = (id?: string) =>
    id ? list.find((m) => m.id === id) : undefined;
  const picked = find(here);
  if (picked) return { model: picked };
  if (!saved) return { model: list[0] };
  const kept = find(saved);
  // an engine that has listed nothing yet has not lost anything
  return kept ? { model: kept } : { gone: models.length ? saved : undefined };
}

export type Defaults = Partial<Record<Task | "voice", string>>;

const key = (baseUrl: string) => `yunshu.console.defaults:${baseUrl}`;

function stored(baseUrl: string): Defaults {
  try {
    const v = JSON.parse(localStorage.getItem(key(baseUrl)) ?? "{}");
    return v && typeof v === "object" && !Array.isArray(v) ? v : {};
  } catch {
    return {};
  }
}

/** What is written down for a task at this engine; "" while nothing is. */
export const savedDefault = (baseUrl: string, task: Task | "voice"): string =>
  stored(baseUrl)[task] ?? "";

export function saveDefault(
  baseUrl: string,
  task: Task | "voice",
  value: string,
): void {
  try {
    localStorage.setItem(
      key(baseUrl),
      JSON.stringify({ ...stored(baseUrl), [task]: value }),
    );
  } catch {
    /* the browser will not keep it */
  }
}

/** The voice by name: the written one, else the first the engine lists, which is then written down. */
export function defaultVoice(
  baseUrl: string,
  voices: readonly { id: string }[],
): { voice?: string; gone?: string } {
  const saved = savedDefault(baseUrl, "voice");
  if (!saved) {
    const first = voices[0]?.id;
    if (first) saveDefault(baseUrl, "voice", first);
    return { voice: first };
  }
  return !voices.length || voices.some((v) => v.id === saved)
    ? { voice: saved }
    : { gone: saved };
}

/** The model a place uses for a task: its own pick, else the task's default, written down here if it was not yet. */
export function modelFor<M extends ModelRow>(
  baseUrl: string,
  task: Task,
  models: readonly M[],
  says: Cards,
  { here }: { here?: string } = {},
): Resolved<M> {
  let saved = savedDefault(baseUrl, task);
  if (!saved) {
    const from = STARTS_WITH[task];
    const other = from && modelFor(baseUrl, from, models, says).model?.id;
    const start =
      (other
        ? resolveModel(task, models, says, { saved: other }).model
        : undefined) ??
      // a message is not to load a large model while one that can do it stands loaded
      candidates(task, models, says).find((m) => m.loaded) ??
      resolveModel(task, models, says).model;
    // before the cards are read, abilities are not the engine's word yet
    if (start && says.size) saveDefault(baseUrl, task, start.id);
    saved = start?.id ?? "";
  }
  return resolveModel(task, models, says, { here, saved });
}
