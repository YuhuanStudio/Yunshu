import { getLocale } from "../i18n/index.ts";
import { byPage, chosen } from "../voice/voices.ts";
/** Which models a live conversation uses, and which loaded ones would stand in their way. No React, no network. */
import { canChat } from "../default-models.ts";
import {
  serves,
  type ModelRow,
  type ModelSays,
  type Role,
} from "../model-takes.ts";

export interface LiveModel {
  id: string;
  kind: string;
  loaded: boolean;
  /** What the engine reports the checkpoint takes and gives: text, image, audio, video. */
  input_modalities?: readonly string[];
  output_modalities?: readonly string[];
  /** Its model card, once read (`GET /models`). */
  card?: ModelSays;
}

/**
 * The status rows with their cards. The caller listens for the cards (useModelCards), so that what a model can do is
 * worked out again when they arrive.
 */
export const withCards = <M extends { id: string }>(
  models: readonly M[],
  cards: ReadonlyMap<string, ModelSays>,
) => models.map((m) => ({ ...m, card: cards.get(m.id) }));

/**
 * The main model answers. Only what it cannot do itself is asked of another: a recognition model writes down what was
 * said when it cannot hear, a speech model reads the answer out when it does not speak.
 */
export interface LiveChoice {
  main: string;
  asr: string;
  tts: string;
  /** The recognition model that writes the person's captions when the main model hears by itself; empty: none. */
  captions: string;
  voice: string;
  /** Hold a button to talk instead of hands-free. */
  hold: boolean;
  /** The model that makes the one request of a search or a picture; empty: the one that answers. */
  task: string;
  /** Searches and pictures may be handed to the background. */
  web: boolean;
  draw: boolean;
  /** The helper for hard questions: an agent with the project it works in, or a local model; all empty: none. */
  harness: string;
  project: string;
  helper: string;
  /** Long-term memory, kept in two notes. */
  memory: boolean;
}

export type LiveRole = "main" | "asr" | "tts";

/** What it takes and gives: the status row's word, else the card's. */
const reads = (m: LiveModel, what: string) =>
  (m.input_modalities ?? m.card?.input)?.includes(what) ?? false;
const gives = (m: LiveModel, what: string) =>
  (m.output_modalities ?? m.card?.output)?.includes(what) ?? false;
const does = (m: LiveModel, role: Role) => serves(rowOf(m), role, m.card);
const rowOf = (m: LiveModel) => m as ModelRow;

const chats = (m: LiveModel) => canChat(rowOf(m), m.card);
export const hears = (m: LiveModel | undefined) => !!m && reads(m, "audio");
/** It hears and answers in speech itself. */
export const ownVoice = (m: LiveModel | undefined) =>
  !!m && hears(m) && gives(m, "audio");
/** The engine serves it as listening while it speaks: its calls are full duplex, and it takes the turns itself. */
export const duplexes = (m: LiveModel | undefined) => !!m?.card?.duplex;

/** Whether captions of the person can be had from another model: it hears by itself and writes none of its own. */
export const wantsCaptions = (m: LiveModel | undefined) =>
  hears(m) && (!ownVoice(m) || (duplexes(m) && !!m?.card?.duplexCaptions));

/** What has to be named for a call with this model. */
export const needs = (main: LiveModel | undefined): LiveRole[] =>
  !main
    ? ["main"]
    : [
        "main",
        ...(hears(main) ? [] : (["asr"] as const)),
        ...(ownVoice(main) ? [] : (["tts"] as const)),
      ];

/** A picture model: the engine draws with it. */
export const draws = (m: LiveModel) => does(m, "draw") && !chats(m);

const CAN: Record<LiveRole, (m: LiveModel) => boolean> = {
  main: chats,
  // sound to words, and no talk of its own
  asr: (m) => does(m, "transcribe") && !chats(m),
  tts: (m) => does(m, "speak") && !chats(m),
};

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

/** The chat models that can take a request of their own beside a call: a search, a hard question. */
export const thinkers = <M extends LiveModel>(models: readonly M[]): M[] =>
  models.filter((m) => chats(m) && !ownVoice(m));

export const canSee = (m: LiveModel | undefined) => !!m && reads(m, "image");

/** The model that answers. */
export const answering = (choice: LiveChoice) => choice.main;

/** The console's default models, for what was not chosen for live conversation itself. */
export interface LiveDefaults {
  chat?: string;
  speak?: string;
  transcribe?: string;
  search?: string;
  voice?: string;
}

const FOLLOWS: Record<LiveRole, keyof LiveDefaults> = {
  main: "chat",
  asr: "transcribe",
  tts: "speak",
};

/** The model named for a role: chosen for live conversation, else the console's default for the task. */
const named = (
  role: LiveRole,
  saved: Partial<LiveChoice>,
  defaults: LiveDefaults,
) => saved[role] || defaults[FOLLOWS[role]] || "";

/** Named models that are not there any more: the call asks for another, and takes none in their place. */
export function goneFor(
  saved: Partial<LiveChoice>,
  models: readonly LiveModel[],
  defaults: LiveDefaults = {},
): string[] {
  if (!models.length) return [];
  const main = models.find(
    (m) => m.id === resolveChoice(saved, models, defaults).main,
  );
  const names = [
    ...needs(main).map((role) => named(role, saved, defaults)),
    saved.web === false ? "" : saved.task || defaults.search || "",
    saved.helper ?? "",
    wantsCaptions(main) ? (saved.captions ?? "") : "",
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
    return want ? "" : (list[0]?.id ?? "");
  };
  const main = pick("main");
  const m = models.find((x) => x.id === main);
  const asr = pick("asr");
  const own = ownVoice(m);
  const listed = own ? (m?.card?.voices ?? []) : [];
  const tts = pick("tts");
  // what is known of the voices of whoever speaks: its card says
  const facts =
    (own ? m : models.find((x) => x.id === tts))?.card?.voiceFacts ?? [];
  const spoken = defaults.voice ?? "";
  // a separate speech model takes the realtime socket's names and the cloned voices only
  const offered =
    own ||
    spoken.startsWith("voice_") ||
    !!chosen(facts, spoken) ||
    (CASCADE_VOICES as readonly string[]).includes(spoken);
  // nobody chose: a voice of the page's language, where the model has one
  const first = byPage(facts, getLocale())[0]?.id;
  let voice = saved.voice || (offered && spoken) || first || "alloy";
  // a model with voices of its own speaks in one of them
  if (listed.length && !listed.includes(voice))
    voice =
      chosen(facts, voice)?.id ??
      (first && listed.includes(first) ? first : listed[0]!);
  const others = thinkers(models).filter((x) => x.id !== main);
  const task = saved.task || defaults.search || (own ? "" : main);
  return {
    main,
    asr,
    tts,
    captions: wantsCaptions(m) ? (saved.captions ?? asr) : "",
    voice,
    hold: saved.hold ?? false,
    task: thinkers(models).some((x) => x.id === task) ? task : "",
    web: saved.web ?? true,
    draw: saved.draw ?? false,
    harness: saved.harness ?? "",
    project: saved.project ?? "",
    helper: others.some((x) => x.id === saved.helper) ? saved.helper! : "",
    memory: saved.memory ?? false,
  };
}

/** What the call needs and has no model for. */
export const missingRoles = (
  choice: LiveChoice,
  models: readonly LiveModel[],
): LiveRole[] =>
  needs(models.find((m) => m.id === choice.main)).filter((r) => !choice[r]);

/**
 * Loaded models that would take the chosen one's place: the engine answers every realtime session with a loaded model
 * that speaks for itself. A speech model need not be unloaded: the session names the one it speaks with.
 */
export function toUnload<M extends LiveModel>(
  choice: LiveChoice,
  models: readonly M[],
): M[] {
  const own = ownVoice(models.find((m) => m.id === choice.main));
  return models.filter(
    (m) =>
      m.loaded && chats(m) && ownVoice(m) && !(own && m.id === choice.main),
  );
}

const KEY = "yunshu.live.choice";

/** A choice saved before there was a main model: its way's model becomes the main one, once. */
function carried(saved: Record<string, unknown>): Partial<LiveChoice> {
  const { mode, think, hear, omni, ...rest } = saved;
  const main =
    (mode === "omni" ? omni : mode === "hear" ? hear : think) ||
    think ||
    hear ||
    omni;
  return {
    ...(rest as Partial<LiveChoice>),
    ...(typeof main === "string" && main ? { main } : {}),
  };
}

/**
 * The model a search of the call runs on: the helper that was chosen, or the default for searching; with neither, the
 * model the person is talking to. The saved choice alone had no name in it when nobody had chosen one.
 */
export const searchesWith = (
  saved: Partial<LiveChoice>,
  call: Pick<LiveChoice, "main" | "task"> | undefined,
): string => saved.task || call?.task || call?.main || saved.main || "";

export function loadChoice(): Partial<LiveChoice> {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "{}") as unknown;
    if (!v || typeof v !== "object") return {};
    if (!["mode", "think", "hear", "omni"].some((k) => k in v))
      return v as Partial<LiveChoice>;
    const now = carried(v as Record<string, unknown>);
    saveChoice(now);
    return now;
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
