import { t } from "./i18n/index.ts";
import { ApiError, loadModel, requestJson, type Connection } from "./api";
import type { LocalModel } from "./admin-models-api";
import { number, type Model } from "./ui";

/** Human facts about one on-disk model: quant, context, size. Unknown parts are left out, not zeroed. */
export function localFacts(m: LocalModel): string[] {
  const out: string[] = [];
  if (m.quantBits != null)
    out.push(t("models.local.quant", { bits: m.quantBits }));
  if (m.contextLength != null)
    out.push(t("models.local.context", { tokens: number(m.contextLength, 0) }));
  if (m.parameters) out.push(m.parameters);
  return out;
}

/**
 * A model that is on the disk but not in the engine's own list, as a row like any other. The engine makes its list when
 * it starts, so a model downloaded since is not in it: that is the engine's business, not a second kind of model.
 */
export const rowOf = (m: LocalModel): Model => ({
  id: m.id,
  // the inventory says "chat" where the engine's list says "llm"
  kind: m.kind === "chat" ? "llm" : (m.kind ?? ""),
  loaded: false,
  loading: false,
  pinned: false,
  size_gb: m.sizeBytes == null ? undefined : m.sizeBytes / 1024 ** 3,
  input_modalities: m.inputModalities,
  output_modalities: m.outputModalities,
  context_length: m.contextLength,
  parameters: m.parameterCount,
  quantization: m.quantBits == null ? null : { bits: m.quantBits },
  disk: {
    path: m.path,
    problem: m.complete
      ? null
      : [t("models.local.incomplete"), m.completeReason]
          .filter(Boolean)
          .join(": "),
  },
});

/** Loads a model; one the engine has not listed is put on its list first. */
export async function loadListed(
  connection: Connection,
  model: Model,
): Promise<unknown> {
  if (model.disk) {
    try {
      await requestJson(connection, "/yunshu/models/register", {
        method: "POST",
        body: { model: model.id, path: model.disk.path },
      });
    } catch (e) {
      const status = e instanceof ApiError ? e.status : 0;
      // 400: the running engine cannot take this folder (404/405: an engine without the route); it finds it when it starts
      if (status === 400 || status === 404 || status === 405)
        throw new Error(t("models.local.cannotRegister", { id: model.id }));
      // 409: it is on the list by now
      if (status !== 409) throw e;
    }
  }
  return loadModel(connection, model.id);
}
