import {
  groupStore,
  newId,
  roleOf,
  updateGroup,
  type Group,
  type GroupMember,
  type RoomFile,
} from "./group-store.ts";
import type { GroupMessage } from "./group-store.ts";
import { dropFile, keepFile, readFile } from "./group-files.ts";
import {
  MAX_ANSWERS,
  calledOn,
  draws,
  drawPrompt,
  heardBy,
  inEarshot,
  whoAnswers,
  type Hear,
} from "./group-talk.ts";
import { t } from "./i18n/index.ts";
import type { McpCall } from "./mcp-entries";
import { mergeMcp } from "./mcp-events.ts";
import { filePart } from "./playground-files.ts";
import type { CompletionBody, CompletionDelta } from "./stream.ts";

/**
 * The rooms that are answering. It lives outside the page, so leaving a room (or the page) does not cut its
 * members off, two rooms can answer at once, and what they said is in the room when you come back.
 */

/** The member who is speaking now. */
export interface Live {
  id: string;
  from: string;
  model: string;
  at: number;
  text: string;
  reasoning: string;
  thinkMs?: number;
  tools: McpCall[];
  usage?: CompletionDelta["usage"];
  unseen?: number;
  /** A member that draws: the words, how far it is, and the picture once made. */
  drawing?: { prompt: string; step?: number; total?: number };
  files?: RoomFile[];
}
export interface Talk {
  live?: Live;
  problem?: { message: string; detail?: string };
  /** Those still to answer when it went wrong, the one that failed first. */
  rest?: string[];
}
export interface TalkEnv {
  /** The model a member speaks with, or nothing when none can. */
  pick: (wanted: string) => string | undefined;
  /** Whether that model can be sent pictures. */
  sees?: (model: string) => boolean;
  /** The image model a drawing member uses, or nothing when there is none. */
  drawer?: (wanted: string) => string | undefined;
  /** One picture, as a data URL. */
  draw?: (
    model: string,
    prompt: string,
    onStep: (step: number, total: number) => void,
    signal: AbortSignal,
  ) => Promise<string>;
  /** Keep a drawn picture among the studio's works. */
  keepWork?: (
    id: string,
    url: string,
    prompt: string,
    model: string,
  ) => Promise<unknown>;
  /** MCP servers the answers may use. */
  mcp: string[];
  stream: (
    body: CompletionBody,
    onDelta: (delta: CompletionDelta) => void,
    signal: AbortSignal,
  ) => Promise<void>;
  describe: (error: unknown) => { message: string; detail?: string };
  /** Fetch what draws tool calls, before the first one arrives. */
  loadTools?: () => Promise<unknown>;
}

let all: Readonly<Record<string, Talk>> = {};
const listeners = new Set<() => void>();
const runs = new Map<string, AbortController>();

export const talks = {
  get: () => all,
  subscribe: (fn: () => void) => {
    listeners.add(fn);
    return () => void listeners.delete(fn);
  },
};
function set(room: string, talk: Talk | undefined) {
  const { [room]: _, ...others } = all;
  all = talk ? { ...others, [room]: talk } : others;
  listeners.forEach((fn) => fn());
}
const roomOf = (id: string) => groupStore.get().find((g) => g.id === id);
const say = (room: string, message: GroupMessage) =>
  updateGroup(room, (g) => ({ ...g, messages: [...g.messages, message] }));

/** Said as it is: not a stream that broke. */
class NoModel extends Error {}

/** Some models begin with their own name, as the others' lines do. */
export const spoken = (text: string, name: string) => {
  const own = text.trim();
  return own.startsWith(name) && /^\s*[:：]/.test(own.slice(name.length))
    ? own.slice(name.length).replace(/^\s*[:：]\s*/, "")
    : own;
};

/** Keep what a member had said, whole or not. */
function keep(room: string, live: Live, cut?: GroupMessage["cut"]) {
  const name = roomOf(room)?.members.find((m) => m.id === live.from)?.name;
  const text = spoken(live.text, name ?? "");
  if (!text && !live.tools.length && !live.files?.length) return false;
  const { usage } = live;
  say(room, {
    id: live.id,
    at: live.at,
    from: live.from,
    to: [],
    text,
    model: live.model,
    ...(live.reasoning
      ? { reasoning: live.reasoning, thinkMs: live.thinkMs }
      : {}),
    ...(live.tools.length ? { tools: live.tools } : {}),
    ...(usage
      ? {
          stats: {
            tokens: usage.completionTokens,
            promptTokens: usage.promptTokens,
            ttftMs: usage.ttftMs,
            latencyMs: Date.now() - live.at,
          },
        }
      : {}),
    ...(live.files ? { files: live.files } : {}),
    ...(live.unseen ? { unseen: live.unseen } : {}),
    ...(cut ? { cut } : {}),
  });
  return true;
}

/** Stop a room. What the speaker had said stays in it, unless `drop`. */
export function stopTalk(room: string, { drop = false } = {}) {
  runs.get(room)?.abort();
  runs.delete(room);
  const live = all[room]?.live;
  set(room, undefined);
  if (live && !drop) keep(room, live, "stopped");
}

export const dismissProblem = (room: string) => set(room, undefined);

// a closed or reloaded tab keeps what was said so far
globalThis.addEventListener?.("pagehide", () => {
  for (const room of [...runs.keys()]) stopTalk(room);
});
// a deleted room stops asking the engine
groupStore.subscribe(() => {
  for (const room of runs.keys())
    if (!roomOf(room)) stopTalk(room, { drop: true });
});

const systemFor = (group: Group, from: string) => {
  const member = group.members.find((m) => m.id === from)!;
  const others = group.members
    .filter((m) => m !== member)
    .map((m) => (roleOf(m) ? `${m.name} (${m.role})` : m.name))
    .join(", ");
  return [
    t("groups.talk.system", { name: member.name, group: group.name }),
    member.role && t("groups.talk.role", { role: member.role }),
    member.notes,
    group.about && t("groups.talk.about", { about: group.about }),
    others && t("groups.talk.others", { others }),
  ]
    .filter(Boolean)
    .join("\n");
};

/**
 * The room's files as one member gets them. `unseen` counts the pictures new to it since it last spoke that
 * its model cannot be shown.
 */
async function hearing(group: Group, member: GroupMember, sees = false) {
  const heard = inEarshot(group.messages);
  const urls = new Map<string, string>();
  for (const f of heard.flatMap((m) => m.files ?? [])) {
    if (f.kind === "image" && !sees) continue;
    const url = await readFile(f.id);
    if (url) urls.set(f.id, url);
  }
  const hear: Hear = (f) => {
    const name = f.name;
    if (f.prompt !== undefined) {
      const note = t("groups.heard.drew", { prompt: f.prompt });
      const url = urls.get(f.id);
      return url
        ? { note, part: filePart({ ...f, url }) }
        : { note: sees ? note : `${note} ${t("groups.heard.unseen")}` };
    }
    if (f.kind === "image" && !sees)
      return {
        note: `${t("groups.heard.picture", { name })} ${t("groups.heard.unseen")}`,
      };
    const url = urls.get(f.id);
    if (!url) return { note: t("groups.heard.gone", { name }) };
    return {
      note:
        f.kind === "image"
          ? t("groups.heard.picture", { name })
          : t("groups.heard.doc", { name }),
      part: filePart({ ...f, url }),
    };
  };
  const spoke = heard.map((m) => m.from).lastIndexOf(member.id);
  const unseen = sees
    ? 0
    : heard
        .slice(spoke + 1)
        .flatMap((m) => m.files ?? [])
        .filter((f) => f.kind === "image").length;
  return { hear, unseen };
}

/** A drawing member's turn: one picture from the words that called on it. */
async function drawn(
  room: string,
  group: Group,
  member: GroupMember,
  env: TalkEnv,
  ctl: AbortController,
): Promise<Live> {
  const model = env.drawer?.(member.model);
  if (!model || !env.draw) throw new NoModel(t("groups.draw.noModel"));
  const prompt = drawPrompt(group, member, group.messages);
  let live: Live = {
    id: newId(),
    from: member.id,
    model,
    at: Date.now(),
    text: "",
    reasoning: "",
    tools: [],
    drawing: { prompt },
  };
  const show = (change: Partial<Live>) => {
    if (ctl.signal.aborted) return;
    live = { ...live, ...change };
    set(room, { live });
  };
  show({});
  const url = await env.draw(
    model,
    prompt,
    (step, total) => show({ drawing: { prompt, step, total } }),
    ctl.signal,
  );
  if (ctl.signal.aborted) return live;
  const id = `image_${newId()}`;
  await keepFile(id, url);
  if (ctl.signal.aborted) {
    void dropFile(id);
    return live;
  }
  void env.keepWork?.(id, url, prompt, model)?.catch(() => {});
  show({
    files: [
      {
        id,
        kind: "image",
        name: `${member.name}.png`,
        size: Math.floor(((url.length - url.indexOf(",") - 1) * 3) / 4),
        prompt,
      },
    ],
  });
  return live;
}

async function answer(
  room: string,
  group: Group,
  from: string,
  env: TalkEnv,
  ctl: AbortController,
): Promise<Live> {
  const member = group.members.find((m) => m.id === from)!;
  if (draws(member)) return drawn(room, group, member, env, ctl);
  const model = env.pick(member.model);
  if (!model) throw new NoModel(t("groups.talk.noModel"));
  let live: Live = {
    id: newId(),
    from,
    model,
    at: Date.now(),
    text: "",
    reasoning: "",
    tools: [],
  };
  const show = (change: Partial<Live>) => {
    if (ctl.signal.aborted) return;
    live = { ...live, ...change };
    set(room, { live });
  };
  show({});
  if (env.mcp.length) await env.loadTools?.();
  const { hear, unseen } = await hearing(group, member, env.sees?.(model));
  if (unseen) show({ unseen });
  if (ctl.signal.aborted) return live;
  let thinkStart: number | undefined;
  await env.stream(
    {
      model,
      messages: [
        { role: "system", content: systemFor(group, from) },
        ...heardBy(group, member, group.messages, t("groups.you"), hear),
      ],
      temperature: 0.7,
      stream_options: { include_usage: true },
      ...(env.mcp.length ? { mcp: env.mcp } : {}),
    },
    (delta) => {
      if (delta.usage) show({ usage: { ...live.usage, ...delta.usage } });
      if (delta.reasoning) {
        thinkStart ??= Date.now();
        show({ reasoning: live.reasoning + delta.reasoning });
      }
      if (delta.content)
        show({
          text: live.text + delta.content,
          ...(thinkStart && live.thinkMs === undefined
            ? { thinkMs: Date.now() - thinkStart }
            : {}),
        });
      if (delta.mcp) {
        const known = live.tools.find((c) => c.id === delta.mcp!.id);
        show({
          tools: mergeMcp(live.tools, {
            ...delta.mcp,
            offset: known?.offset ?? {
              reasoning: live.reasoning.length,
              content: live.text.length,
            },
          } as McpCall) as McpCall[],
        });
      }
    },
    ctl.signal,
  );
  return live;
}

/** The members answering what was said last, one after another. `queue` resumes after a failure. */
export async function talk(room: string, env: TalkEnv, queue?: string[]) {
  stopTalk(room);
  const first = roomOf(room);
  const said = first?.messages.at(-1);
  if (!first || !said) return;
  const next = [...(queue ?? whoAnswers(first, said))];
  if (!next.length) return;
  const ctl = new AbortController();
  runs.set(room, ctl);
  try {
    for (let n = 0; next.length && n < MAX_ANSWERS; n++) {
      const from = next[0]!;
      const now = roomOf(room);
      if (!now || ctl.signal.aborted) return;
      if (!now.members.some((m) => m.id === from)) {
        next.shift();
        continue;
      }
      const done = await answer(room, now, from, env, ctl);
      // stopped while the last words arrived: stopTalk has already kept them
      if (ctl.signal.aborted) return;
      next.shift();
      set(room, {});
      if (!keep(room, done)) continue;
      for (const called of calledOn(now, from, done.text))
        if (!next.includes(called)) {
          next.push(called);
          say(room, {
            id: newId(),
            at: Date.now(),
            text: "",
            to: [],
            handoff: { from, to: called },
          });
        }
    }
    set(room, undefined);
  } catch (error) {
    if (ctl.signal.aborted) return;
    const live = all[room]?.live;
    const problem =
      error instanceof NoModel
        ? { message: error.message }
        : env.describe(error);
    set(room, { problem, rest: next });
    if (live) keep(room, live, "failed");
  } finally {
    if (runs.get(room) === ctl) runs.delete(room);
  }
}

/** Ask again, from the member that failed: those who had answered do not speak twice. */
export function retryTalk(room: string, env: TalkEnv) {
  const rest = all[room]?.rest;
  updateGroup(room, (g) =>
    g.messages.at(-1)?.cut === "failed"
      ? { ...g, messages: g.messages.slice(0, -1) }
      : g,
  );
  return talk(room, env, rest);
}
