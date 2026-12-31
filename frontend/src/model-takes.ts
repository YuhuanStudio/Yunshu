import { parseVoices, type Voice } from "./voice/voices.ts";
/**
 * What each model takes and gives, as the engine reports it: the status row's `input_modalities` / `output_modalities`
 * and the model card's `api.endpoints`, `tools.supported` and `request_parameters` (`GET /models`). Nothing is read
 * from a model's name. What the engine does not report is `undefined` here, and each caller takes the safe side.
 */
import { useEffect, useSyncExternalStore } from "react";
import { requestJson, type Connection } from "./api.ts";

export interface ModelRow {
  id: string;
  kind: string;
  loaded: boolean;
  size_gb?: number;
  input_modalities?: readonly string[];
  output_modalities?: readonly string[];
}
export interface ModelSays {
  endpoints?: readonly string[];
  tools?: boolean;
  input?: readonly string[];
  output?: readonly string[];
  /** The engine serves it as one that listens while it speaks. */
  duplex?: boolean;
  /** Such a talk can also write down what the person says, with a recognition model beside it. */
  duplexCaptions?: boolean;
  /** The picture model redraws from a source picture by a strength, rather than following an instruction. */
  redraws?: boolean;
  /** The picture model makes a picture bigger; it takes no words. */
  upscales?: boolean;
  /** The picture model can show a halfway picture, which the stream route needs. */
  previews?: boolean;
  /** The voices a model that speaks can be asked for. */
  voices?: readonly string[];
  /** What the engine says of each of them. */
  voiceFacts?: readonly Voice[];
  /** A video sent to the model reaches it with its sound. */
  videoSound?: boolean;
}

let cards: ReadonlyMap<string, ModelSays> = new Map();
let readFor = "";
const listeners = new Set<() => void>();
const subscribe = (cb: () => void) => {
  listeners.add(cb);
  return () => void listeners.delete(cb);
};
/** The checkpoint can, and the engine does not list it among what it does not serve yet. */
export const servesDuplex = (c: unknown): boolean => {
  const own = c as { full_duplex?: unknown; not_served?: unknown } | null;
  return (
    own?.full_duplex === true &&
    !(list(own.not_served) ?? []).includes("full duplex")
  );
};
const list = (v: unknown) => (Array.isArray(v) ? (v as string[]) : undefined);

export function readCards(body: unknown): Map<string, ModelSays> {
  const data = (body as { data?: unknown } | null)?.data;
  return new Map(
    (Array.isArray(data) ? data : []).map((m: Record<string, any>) => {
      const y = m.yunshu ?? {};
      return [
        String(m.id),
        {
          endpoints: list(y.api?.endpoints),
          tools:
            typeof y.tools?.supported === "boolean"
              ? y.tools.supported
              : undefined,
          input: list(y.input_modalities),
          output: list(y.output_modalities),
          duplex: servesDuplex(y.checkpoint_modalities),
          duplexCaptions: y.checkpoint_modalities?.duplex_captions === true,
          redraws: !!y.request_parameters?.denoise_strength,
          upscales: !!y.request_parameters?.softness,
          previews: y.request_parameters
            ? !!y.request_parameters.partial_images
            : undefined,
          voices: list(y.audio?.voices),
          voiceFacts: parseVoices({ data: y.audio?.voice_details }),
          videoSound: y.audio?.video_sound === true,
        },
      ];
    }),
  );
}

export const currentCards = () => cards;

/** The cards, read again when a model appears or goes. */
export function useModelCards(
  connection: Connection,
  models: readonly { id: string }[] | undefined,
  enabled = true,
): ReadonlyMap<string, ModelSays> {
  const ids = (models ?? []).map((m) => m.id).join("\n");
  useEffect(() => {
    const key = `${connection.baseUrl}\n${connection.token}\n${ids}`;
    if (!enabled || !ids || key === readFor) return;
    readFor = key;
    requestJson(connection, "/models").then(
      (body) => {
        cards = readCards(body);
        listeners.forEach((l) => l());
      },
      // an older engine: the status rows and the fallbacks stand
      () => void (readFor = ""),
    );
  }, [connection.baseUrl, connection.token, ids, enabled]);
  return useSyncExternalStore(
    subscribe,
    () => cards,
    () => cards,
  );
}

const side = (
  m: ModelRow | undefined,
  card: ModelSays | undefined,
  which: "input" | "output",
) => (m ? (m[`${which}_modalities`] ?? card?.[which]) : undefined);

/** Whether the model takes this in. False when the engine does not say. */
export const takes = (
  m: ModelRow | undefined,
  what: "image" | "audio" | "video",
  card?: ModelSays,
) => !!side(m, card, "input")?.includes(what);

export type Role =
  | "draw"
  | "edit"
  | "video"
  | "speak"
  | "transcribe"
  | "translate"
  | "read"
  | "embed"
  | "rerank";

const PATHS: Record<Role, readonly string[]> = {
  draw: ["/v1/images/generations"],
  edit: ["/v1/images/edits"],
  video: ["/v1/videos", "/v1/video/generations"],
  speak: ["/v1/audio/speech"],
  transcribe: ["/v1/audio/transcriptions"],
  translate: ["/v1/audio/translations"],
  read: ["/v1/ocr"],
  embed: ["/v1/embeddings"],
  rerank: ["/rerank", "/v1/rerank"],
};
/** Only for an engine whose cards carry no endpoints. */
const OLD_KIND: Record<Role, readonly string[]> = {
  draw: ["image_gen"],
  edit: ["image_gen"],
  video: ["video"],
  speak: ["tts"],
  transcribe: ["asr"],
  translate: ["asr"],
  read: ["ocr", "vlm"],
  embed: ["embedding"],
  rerank: ["reranker"],
};

/** Whether the engine serves this work with this model. */
export function serves(
  m: ModelRow,
  role: Role,
  card: ModelSays | undefined,
): boolean {
  if (!card?.endpoints) return OLD_KIND[role].includes(m.kind.toLowerCase());
  const has = PATHS[role].some((p) => card.endpoints!.includes(p));
  // a chat model also lists an embeddings route; reading a picture is also what any model that sees can do
  if (role === "embed")
    return has && !!side(m, card, "output")?.includes("embedding");
  if (role === "read")
    return (
      has ||
      (card.endpoints.includes("/v1/chat/completions") &&
        takes(m, "image", card))
    );
  return has;
}

/** The models that serve a role, loaded first. */
export const serving = <T extends ModelRow>(
  models: readonly T[],
  role: Role,
  says: ReadonlyMap<string, ModelSays>,
): T[] =>
  models
    .filter((m) => serves(m, role, says.get(m.id)))
    .sort((a, b) => Number(b.loaded) - Number(a.loaded));
