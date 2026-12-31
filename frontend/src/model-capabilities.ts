import { useEffect, useSyncExternalStore } from "react";
import { requestJson, type Connection } from "./api.ts";
import {
  THINKING,
  THINKING_SWITCH,
  type Thinking,
} from "./playground-library.ts";
import { identityOf, modalitiesOf } from "./model-directory.ts";

/**
 * What each model can do, from the card GET /models carries for every model (`yunshu.capability_tags`).
 * The status rows do not carry it, so a page that shows models asks once.
 */
type Card = {
  id: string;
  yunshu?: { capability_tags?: unknown };
  capabilities?: {
    thinking?: { supported?: boolean };
    effort?: { supported?: boolean };
    server_tools?: { code_execution?: { supported?: boolean } };
  };
};
/** The marks of a model that has a switch for thinking and no efforts, and of one that does not think. */
const THINK_SWITCH = "think-switch",
  THINK_NOT = "think-not";
/** The mark of a model whose engine has its code sandbox off. */
export const NO_CODE = "no-code";

let known: ReadonlyMap<string, readonly string[]> = new Map();
let onDisk: ReadonlyMap<string, readonly string[]> = new Map();
let cards: ReadonlyMap<string, readonly string[]> = new Map();
const settle = () => {
  // what the engine says of a model it lists goes before what its files say
  known = new Map([...onDisk, ...cards]);
  listeners.forEach((l) => l());
};
/** What models on the disk can do, for the ones the engine has not listed. Its inventory calls thinking "reasoning". */
export function noteDiskCapabilities(
  models: readonly { id: string; capabilities: readonly string[] }[],
) {
  onDisk = new Map(
    models.map((m) => [
      m.id,
      m.capabilities.map((c) => (c === "reasoning" ? "thinking" : c)),
    ]),
  );
  settle();
}
const listeners = new Set<() => void>();
const subscribe = (cb: () => void) => {
  listeners.add(cb);
  return () => void listeners.delete(cb);
};

export function useLoadCapabilities(
  connection: Connection,
  /** The ids the page knows: the list is read again when a model appears or goes. */
  ids: string,
  enabled: boolean,
) {
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    requestJson<{ data?: Card[] }>(connection, "/models", {
      signal: controller.signal,
    }).then(
      (body) => {
        cards = new Map(
          (body?.data ?? []).map((m) => {
            const tags = m.yunshu?.capability_tags;
            return [
              m.id,
              [
                ...(Array.isArray(tags) ? (tags as string[]) : []),
                ...(m.capabilities?.server_tools?.code_execution?.supported ===
                false
                  ? [NO_CODE]
                  : []),
                ...(m.capabilities?.thinking?.supported === false
                  ? [THINK_NOT]
                  : m.capabilities?.effort?.supported === false
                    ? [THINK_SWITCH]
                    : []),
              ],
            ];
          }),
        );
        settle();
      },
      () => {}, // an older engine: the models show without capability marks
    );
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, ids, enabled]);
}

/** The engine's tags in YunUI's capability keys (CapabilityIcon, CapabilityBadge, ModelCard). */
const YUNUI: Record<string, string> = {
  vision: "vision",
  tools: "function_calling",
  thinking: "thinking",
  speech: "tts",
  transcription: "stt",
};
export const yunuiCapabilities = (tags: readonly string[]) =>
  Object.keys(YUNUI)
    .filter((tag) => tags.includes(tag))
    .map((tag) => YUNUI[tag]);

/** A model's capability keys. Sight is also told by its modalities, as the model picker reads it. */
export function capabilitiesOf(
  id: string,
  cards: ReadonlyMap<string, readonly string[]>,
): string[] {
  const tags = [...(cards.get(id) ?? [])];
  const identity = identityOf(id);
  if (
    ["llm", "vlm", "omni"].includes(identity.kind ?? "") &&
    modalitiesOf(identity).inputs.includes("image")
  )
    tags.push("vision");
  return yunuiCapabilities(tags);
}

/** Whether a model can be sent pictures: its card says so, or it is a vision or omni model. */
export const canSee = (model: { id: string; kind: string }) =>
  /vlm|omni/i.test(model.kind) ||
  capabilitiesOf(model.id, known).includes("vision");

export function useCapabilities(id: string): string[] {
  const all = useSyncExternalStore(
    subscribe,
    () => known,
    () => known,
  );
  return capabilitiesOf(id, all);
}

/** The engine says it will not run code for this model; unknown is not a refusal. */
export const useCodeOff = (id: string): boolean =>
  useSyncExternalStore(
    subscribe,
    () => !!known.get(id)?.includes(NO_CODE),
    () => false,
  );

const NONE: readonly Thinking[] = [];
/** The choices of thinking a model has: none, a switch, or efforts. An engine that does not say gets them all. */
export const useThinkingLevels = (id: string): readonly Thinking[] =>
  useSyncExternalStore(
    subscribe,
    () => {
      const marks = known.get(id);
      return marks?.includes(THINK_NOT)
        ? NONE
        : marks?.includes(THINK_SWITCH)
          ? THINKING_SWITCH
          : THINKING;
    },
    () => THINKING,
  );
