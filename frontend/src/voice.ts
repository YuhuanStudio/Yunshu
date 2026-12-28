import { loadModel, type Connection } from "./api";
import { postJson } from "./studio/studio-net";
import { parseTranscript } from "./studio/studio-lib";

/** A spoken prompt as text, by the engine's own transcription route (the model is loaded first if it is not). */
export async function transcribe(
  connection: Connection,
  model: { id: string; loaded: boolean },
  clip: Blob,
): Promise<string> {
  if (!model.loaded) await loadModel(connection, model.id, {});
  const form = new FormData();
  form.append("file", clip, "recording.webm");
  form.append("model", model.id);
  form.append("response_format", "json");
  return parseTranscript(
    await postJson<unknown>(connection, "/audio/transcriptions", { form }),
  ).text.trim();
}
