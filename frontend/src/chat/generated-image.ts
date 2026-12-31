/** A picture the chat model drew with the engine's `image_generation` tool. */
export interface GeneratedImage {
  /** The item's id: `ig_…`. */
  id: string;
  status: "running" | "done" | "failed";
  /** The prompt the model wrote; known once the call is over. */
  prompt?: string;
  size?: string;
  /** The picture itself, as a data URL. */
  url?: string;
  /** Why it was not drawn, in the engine's words; absent when it gave none. */
  reason?: string;
  /** Drawn by the console asking the picture model itself, not by the chat model's tool. */
  by?: "edit" | "retry";
  /** How much reasoning and answer had arrived when the call started: the reply is drawn in that order. */
  offset?: { reasoning: number; content: number };
}

/** Fold one event into the reply's pictures: the same id is the same call. */
export function mergeImage(
  images: readonly GeneratedImage[] | undefined,
  next: GeneratedImage,
): GeneratedImage[] {
  const list = [...(images ?? [])];
  const at = list.findIndex((i) => i.id === next.id);
  if (at < 0) list.push(next);
  else list[at] = { ...list[at], ...next };
  return list;
}

/**
 * The finished calls as the Responses items the next turn sends back. The engine rebuilds the call from the
 * prompt and its own record of what the model read, so the picture itself is not sent again.
 */
export const replayItems = (images: readonly GeneratedImage[]) =>
  images
    .filter((i) => i.status === "done" && i.prompt)
    .map((i) => ({
      type: "image_generation_call",
      id: i.id,
      status: "completed",
      result: null,
      revised_prompt: i.prompt,
      ...(i.size ? { size: i.size } : {}),
    }));
