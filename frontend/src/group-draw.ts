import { ApiError, loadModel, type Connection } from "./api.ts";
import { t } from "./i18n/index.ts";
import { postStream } from "./studio/studio-net.ts";
import { imageStreamStep } from "./studio/studio-lib.ts";

/** One picture through the engine's image route, as the studio asks for one; a data URL comes back. */
export async function drawPicture(
  connection: Connection,
  model: { id: string; loaded: boolean },
  prompt: string,
  {
    size = "1024x1024",
    signal,
    onStep,
  }: {
    size?: string;
    signal?: AbortSignal;
    onStep?: (step: number, total: number) => void;
  } = {},
): Promise<string> {
  if (!model.loaded) await loadModel(connection, model.id, { signal });
  let image = "";
  let error = "";
  await postStream(
    connection,
    "/images/generations/stream",
    { model: model.id, prompt, size, n: 1, response_format: "b64_json" },
    (e) => {
      if (e.done) return;
      const s = imageStreamStep(e.data);
      if (s.kind === "progress") onStep?.(s.step, s.total);
      else if (s.kind === "final") image = s.image;
      else if (s.kind === "error") error = s.message;
    },
    signal,
  );
  if (error || !image)
    throw new ApiError(t("groups.draw.failed"), 500, error || undefined);
  return `data:image/png;base64,${image}`;
}
