/** Which models a live conversation uses, and which loaded ones would stand in their way. No React, no network. */
import { canChat } from "../default-models.ts";
import {
  currentCards,
  serves,
  servesDuplex,
  type ModelRow,
  type Role,
} from "../model-takes.ts";

export interface LiveModel {
  id: string;
  kind: string;
  loaded: boolean;
  /** What the engine reports the checkpoint takes and gives: text, image, audio, video. */
  input_modalities?: readonly string[];
  output_modalities?: readonly string[];
  checkpoint_modalities?: { full_duplex: boolean; not_served: string[] } | null;
}

/**
 * "combo": a recognition model writes down what was said and a chat model answers. "hear": the chat model takes the
 * sound itself. Both speak with a speech model. "omni": one model hears and speaks. "duplex": one model that listens
 * while it speaks, and takes the turns itself.
 */
export type LiveMode = "combo" | "hear" | "omni" | "duplex";
export const MODES: readonly LiveMode[] = ["combo", "hear", "omni", "duplex"];

export interface LiveChoice {
  mode: LiveMode;
  asr: string;
  think: string;
  tts: string;
  hear: string;
  omni: string;
  duplex: string;
  /** The recognition model that writes the captions when the model hears; empty: none. */
  captions: string;
  voice: string;
  /** Hold a button to talk instead of hands-free. */
  hold: boolean;
  /** The model that makes the one request of a search or a picture; empty: the one that answers. */
  task: string;
  /** Searches and pictures may be handed to the background. */
  web: boolean;
  draw: boolean;
  /** The agent and project for tasks of more than one step; both empty: none. */
  harness: string;
  project: string;
  /** Long-term memory, kept in two notes. */
  memory: boolean;
}

export type LiveRole = "asr" | "think" | "tts" | "hear" | "omni" | "duplex";

const cardOf = (m: LiveModel) => currentCards().get(m.id);
/** What it takes and gives: the status row's word, else the card's. */
const reads = (m: LiveModel, what: string) =>
  (m.input_modalities ?? cardOf(m)?.input)?.includes(what) ?? false;
const gives = (m: LiveModel, what: string) =>
  (m.output_modalities ?? cardOf(m)?.output)?.includes(what) ?? false;
const does = (m: LiveModel, role: Role) => serves(rowOf(m), role, cardOf(m));
const rowOf = (m: LiveModel) => m as ModelRow;

const chats = (m: LiveModel) => canChat(rowOf(m), cardOf(m));
/** It answers in speech itself, and hears. */
const speaks = (m: LiveModel) =>
  chats(m) && reads(m, "audio") && gives(m, "audio");

const duplexes = (m: LiveModel) =>
  servesDuplex(m.checkpoint_modalities) || !!cardOf(m)?.duplex;

/** A picture model: the engine draws with it. */
export const draws = (m: LiveModel) => does(m, "draw") && !chats(m);

const CAN: Record<LiveRole, (m: LiveModel) => boolean> = {
  // sound to words, and no talk of its own
  asr: (m) => does(m, "transcribe") && !chats(m),
  think: (m) => chats(m) && !speaks(m),
  tts: (m) => does(m, "speak") && !chats(m),
  hear: (m) => chats(m) && !speaks(m) && reads(m, "audio"),
  // one that listens while it speaks is talked to that way: its sessions are full duplex whatever is chosen
  omni: (m) => speaks(m) && !duplexes(m),
  duplex: (m) => chats(m) && duplexes(m),
};

const ROLES: Record<LiveMode, readonly LiveRole[]> = {
  combo: ["asr", "think", "tts"],
  hear: ["hear", "tts"],
  omni: ["omni"],
  duplex: ["duplex"],
};
export const rolesOf = (mode: LiveMode) => ROLES[mode];

/** The voice names the realtime socket takes for a speech model that lists none of its own (session_config.py). */
export const CASCADE_VOICES = [
  "alloy",
  "ash",
  "ballad",
  "cedar",
  "coral",
  "echo",
  "marin",
  "sage",
  "shimmer",
  "verse",
] as const;

export const modelsFor = <M extends LiveModel>(
  models: readonly M[],
  role: LiveRole,
): M[] => models.filter(CAN[role]);

/** The ways the models at hand can do. */
export const waysFor = (models: readonly LiveModel[]) =>
  MODES.filter((mode) => ROLES[mode].every((r) => models.some(CAN[r])));

export const canSee = (m: LiveModel | undefined) => !!m && reads(m, "image");

/** The model that answers in the chosen way. */
export const answering = (choice: LiveChoice) =>
  choice.mode === "duplex"
    ? choice.duplex
    : choice.mode === "omni"
      ? choice.omni
      : choice.mode === "hear"
        ? choice.hear
        : choice.think;

/** The console's default models, for what was not chosen for live conversation itself. */
export interface LiveDefaults {
  chat?: string;
  speak?: string;
  transcribe?: string;
  search?: string;
  voice?: string;
}

const FOLLOWS: Record<LiveRole, keyof LiveDefaults | undefined> = {
  asr: "transcribe",
  think: "chat",
  tts: "speak",
  hear: "chat",
  omni: undefined,
  duplex: undefined,
};

/** The model named for a role: chosen for live conversation, else the console's default for the task. */
const named = (
  role: LiveRole,
  saved: Partial<LiveChoice>,
  defaults: LiveDefaults,
) => {
  const follows = FOLLOWS[role];
  return saved[role] || (follows && defaults[follows]) || "";
};

/** Named models that are not there any more: the call asks for another, and takes none in their place. */
export function goneFor(
  mode: LiveMode,
  saved: Partial<LiveChoice>,
  models: readonly LiveModel[],
  defaults: LiveDefaults = {},
): string[] {
  if (!models.length) return [];
  const names = [
    ...ROLES[mode].map((role) => named(role, saved, defaults)),
    saved.web === false ? "" : saved.task || defaults.search || "",
    mode === "hear" ? (saved.captions ?? "") : "",
  ];
  return [
    ...new Set(names.filter((n) => n && !models.some((m) => m.id === n))),
  ];
}

/**
 * What a call uses: the choice made for live conversation, else the default for the task, else (nothing named yet)
 * the first model that can. A name that is gone leaves its place empty.
 */
export function resolveChoice(
  saved: Partial<LiveChoice>,
  models: readonly LiveModel[],
  defaults: LiveDefaults = {},
): LiveChoice {
  const pick = (role: LiveRole) => {
    const list = modelsFor(models, role);
    const want = named(role, saved, defaults);
    if (list.some((m) => m.id === want)) return want;
    // a chat default that cannot hear is not lost: the first that hears starts this way
    const unfit =
      role === "hear" && !saved.hear && models.some((m) => m.id === want);
    return want && !unfit ? "" : (list[0]?.id ?? "");
  };
  const omni = pick("omni");
  const asr = pick("asr");
  const ways = waysFor(models);
  const think = pick("think");
  const mode =
    saved.mode && ways.includes(saved.mode) ? saved.mode : (ways[0] ?? "combo");
  const spoken = defaults.voice ?? "";
  // a separate speech model takes the realtime socket's names and the cloned voices only
  const offered =
    mode === "omni" ||
    mode === "duplex" ||
    spoken.startsWith("voice_") ||
    (CASCADE_VOICES as readonly string[]).includes(spoken);
  const task = saved.task || defaults.search || think;
  return {
    mode,
    asr,
    think,
    tts: pick("tts"),
    hear: pick("hear"),
    omni,
    duplex: pick("duplex"),
    captions: saved.captions ?? asr,
    voice: saved.voice || (offered && spoken) || "alloy",
    hold: saved.hold ?? false,
    task: modelsFor(models, "think").some((m) => m.id === task) ? task : "",
    web: saved.web ?? true,
    draw: saved.draw ?? false,
    harness: saved.harness ?? "",
    project: saved.project ?? "",
    memory: saved.memory ?? false,
  };
}

/** The roles of the chosen way that have no model. */
export const missingRoles = (choice: LiveChoice): LiveRole[] =>
  ROLES[choice.mode].filter((r) => !choice[r]);

/**
 * Loaded models that would take the chosen one's place: the engine answers every realtime session with a loaded model
 * that speaks for itself. A speech model need not be unloaded: the session names the one it speaks with.
 */
export function toUnload<M extends LiveModel>(
  choice: LiveChoice,
  models: readonly M[],
): M[] {
  return models.filter((m) => {
    if (!m.loaded) return false;
    if (choice.mode === "omni" || choice.mode === "duplex")
      return speaks(m) && m.id !== answering(choice);
    return speaks(m);
  });
}

const KEY = "yunshu.live.choice";

export function loadChoice(): Partial<LiveChoice> {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "{}") as unknown;
    return v && typeof v === "object" ? (v as Partial<LiveChoice>) : {};
  } catch {
    return {};
  }
}

export function saveChoice(choice: Partial<LiveChoice>): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(choice));
  } catch {
    /* without storage the choice lasts as long as the page */
  }
}
