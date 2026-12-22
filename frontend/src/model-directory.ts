import { useSyncExternalStore } from "react";
import type { EngineModelStatus } from "./api";
import type { LocalModel } from "./admin-models-api";

/**
 * Who a model is: the name the engine gives it, its developer and what it takes in and gives out.
 * The engine derives these (model_identity.py); the console only looks them up by id, so a page that holds
 * nothing but an id (a request row, a log line, a setting) still shows name + icon. An older engine
 * that reports none of it falls back to the id itself as the name; nothing is guessed from the id here.
 */
export interface ModelIdentity {
  id: string;
  name: string;
  /** True when the name is the engine's, false when it is only the id. */
  named: boolean;
  developer: string | null;
  developerHfOwner: string | null;
  family: string | null;
  kind: string | null;
  inputs: string[];
  outputs: string[];
  parameters: number | null;
  quantBits: number | null;
  contextLength: number | null;
}

const directory = new Map<string, ModelIdentity>();
const listeners = new Set<() => void>();
let version = 0;

const bare = (id: string): ModelIdentity => ({
  id,
  name: id,
  named: false,
  developer: null,
  developerHfOwner: null,
  family: null,
  kind: null,
  inputs: [],
  outputs: [],
  parameters: null,
  quantBits: null,
  contextLength: null,
});

const strings = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];

/** The identity a status row carries. */
export function identityFromStatus(m: EngineModelStatus): ModelIdentity {
  const name = m.display_name?.trim();
  return {
    id: m.id,
    name: name || m.id,
    named: !!name,
    developer: m.developer ?? null,
    developerHfOwner: m.developer_hf_owner ?? null,
    family: m.family_name ?? null,
    kind: m.kind,
    inputs: strings(m.input_modalities),
    outputs: strings(m.output_modalities),
    parameters: typeof m.parameters === "number" ? m.parameters : null,
    quantBits: m.quantization?.bits ?? null,
    contextLength: m.context_length ?? null,
  };
}

/** The identity an on-disk inventory row carries. */
export function identityFromLocal(m: LocalModel): ModelIdentity {
  const name = m.displayName?.trim();
  return {
    ...bare(m.id),
    name: name || m.id,
    named: !!name,
    developer: m.developer,
    developerHfOwner: m.developerHfOwner,
    kind: m.kind,
    inputs: m.inputModalities,
    outputs: m.outputModalities,
    quantBits: m.quantBits,
    contextLength: m.contextLength,
  };
}

/** Replace what is known about these ids (status rows and local rows both feed it; later calls win per id). */
export function updateModelDirectory(items: ModelIdentity[]): void {
  let changed = false;
  for (const next of items) {
    const prev = directory.get(next.id);
    if (prev && JSON.stringify(prev) === JSON.stringify(next)) continue;
    // A status row without identity must not erase what a fuller row already told us.
    if (prev?.named && !next.named) continue;
    directory.set(next.id, next);
    changed = true;
  }
  if (!changed) return;
  version += 1;
  for (const l of listeners) l();
}

export function clearModelDirectory(): void {
  directory.clear();
  version += 1;
  for (const l of listeners) l();
}

/** The identity of an id (an alias or "org/name" id resolves by its last segment too); never throws. */
export function identityOf(id: string): ModelIdentity {
  const hit = directory.get(id);
  if (hit) return hit;
  const tail = id.split("/").filter(Boolean).at(-1);
  if (tail && tail !== id) {
    const byTail = directory.get(tail);
    if (byTail) return byTail;
  }
  return bare(id);
}

/** Display name of a model id. */
export const nameOf = (id: string): string => {
  const i = identityOf(id);
  // Not named by the engine: the id without its org prefix, as the console always showed it.
  return i.named ? i.name : (id.split("/").filter(Boolean).at(-1) ?? id);
};

/** Re-render when the directory changes; call from a component that shows names it did not get as props. */
export function useModelDirectory(): number {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    () => version,
    () => version,
  );
}

export const MODALITIES = ["text", "image", "audio", "video"] as const;

/** Inputs and outputs to draw: the engine's own modality lists, else the kind's fixed shape. */
export function modalitiesOf(
  i: Pick<ModelIdentity, "inputs" | "outputs" | "kind">,
): {
  inputs: string[];
  outputs: string[];
} {
  if (i.inputs.length || i.outputs.length)
    return { inputs: i.inputs, outputs: i.outputs };
  switch (i.kind) {
    case "llm":
      return { inputs: ["text"], outputs: ["text"] };
    case "vlm":
      return { inputs: ["text", "image"], outputs: ["text"] };
    case "omni":
      return { inputs: ["text", "image", "audio"], outputs: ["text", "audio"] };
    case "embedding":
      return { inputs: ["text"], outputs: ["embedding"] };
    case "reranker":
    case "classifier":
      return { inputs: ["text"], outputs: ["score"] };
    case "asr":
      return { inputs: ["audio"], outputs: ["text"] };
    case "tts":
      return { inputs: ["text"], outputs: ["audio"] };
    case "image_gen":
      return { inputs: ["text"], outputs: ["image"] };
    case "ocr":
      return { inputs: ["image"], outputs: ["text"] };
    case "video":
      return { inputs: ["text"], outputs: ["video"] };
    default:
      return { inputs: [], outputs: [] };
  }
}
