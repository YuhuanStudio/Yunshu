import { currentCards } from "./model-takes.ts";
import { ApiError, loadModel, type Connection } from "./api.ts";
import { t } from "./i18n/index.ts";
import { postJson, postStream } from "./studio/studio-net.ts";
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
  const asked = { model: model.id, prompt, size, n: 1 };
  // no halfway picture to stream: the model's card says so, and the stream route refuses it
  if (currentCards().get(model.id)?.previews === false) {
    const made = await postJson<{ data?: { b64_json?: string }[] }>(
      connection,
      "/images/generations",
      { json: { ...asked, response_format: "b64_json" } },
      signal,
    );
    const b64 = made.data?.[0]?.b64_json;
    if (!b64) throw new ApiError(t("groups.draw.failed"), 500);
    return `data:image/png;base64,${b64}`;
  }
  let image = "";
  let error = "";
  await postStream(
    connection,
    "/images/generations/stream",
    { ...asked, response_format: "b64_json" },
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
