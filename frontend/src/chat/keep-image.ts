import { newId, studioHistory } from "../studio/studio-history.ts";
import type { GeneratedImage } from "./generated-image.ts";

export const imageBlob = (dataUrl: string) =>
  new Blob(
    [
      Uint8Array.from(atob(dataUrl.slice(dataUrl.indexOf(",") + 1)), (c) =>
        c.charCodeAt(0),
      ),
    ],
    { type: "image/png" },
  );

/** A picture drawn in a chat stands among the studio's works, so every picture is in one place. */
export async function keepImage(image: GeneratedImage, model: string) {
  if (!image.url) return;
  await studioHistory().put({
    id: newId("image"),
    kind: "image",
    createdAt: Date.now(),
    title: image.prompt ?? "",
    model,
    meta: {
      size: image.size ?? "",
      mode: "generate",
      from: "chat",
      source: image.id,
    },
    blob: imageBlob(image.url),
  });
}
