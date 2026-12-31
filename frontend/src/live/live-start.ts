/** From a choice of models to a session: unload what would stand in the way, load what is chosen. */
import { loadModel, unloadModel, ApiError, type Connection } from "../api";
import { realtimeTarget } from "../realtime-probe";
import { t } from "../i18n/index.ts";
import { modelLabel } from "../ui";
import {
  answering,
  duplexes,
  hears,
  needs,
  ownVoice,
  toUnload,
  type LiveChoice,
  type LiveModel,
} from "./live-models";
import type { LiveConfig } from "./live-session";
import { TASK_INSTRUCTIONS } from "./task-tools";

/** What the model is told about speaking. It reads nothing aloud, so no markup. */
const SPOKEN = `You are in a spoken conversation. Answer the way people talk: short, natural sentences, in the language the person spoke. Never use Markdown, lists, code blocks or emoji.`;

export async function prepareModels(
  connection: Connection,
  choice: LiveChoice,
  models: readonly LiveModel[],
): Promise<void> {
  for (const m of toUnload(choice, models)) {
    try {
      await unloadModel(connection, m.id);
    } catch (e) {
      if (e instanceof ApiError && e.status === 409)
        throw new ApiError(
          t("studio.live.unloadBusy", { model: modelLabel(m.id) }),
          409,
          e.detail,
        );
      throw e;
    }
  }
  // the engine uses only what is loaded, for the recognition and the voice as for the reply
  const main = models.find((m) => m.id === choice.main);
  const wanted = needs(main).map((role) => choice[role]);
  if (choice.captions) wanted.push(choice.captions);
  for (const id of wanted)
    if (!models.find((m) => m.id === id)?.loaded)
      await loadModel(connection, id);
}

export function liveConfig(
  connection: Connection,
  choice: LiveChoice,
  models: readonly LiveModel[],
  chat: {
    context?: LiveConfig["context"];
    system?: string;
    tools?: LiveConfig["tools"];
  } = {},
): LiveConfig {
  const target = realtimeTarget(connection);
  const model = answering(choice);
  const main = models.find((m) => m.id === model);
  const omni = ownVoice(main);
  const hear = !omni && hears(main);
  return {
    url: `${target.url}?model=${encodeURIComponent(model)}`,
    protocols: target.protocols,
    model,
    omni,
    asr: omni ? "" : hear ? choice.captions : choice.asr,
    speech: omni ? undefined : choice.tts,
    hear,
    // a full-duplex talk writes the person's words only when it is given a model for them
    captions: duplexes(main) ? choice.captions : "",
    voice: choice.voice,
    instructions: [
      chat.system?.trim(),
      SPOKEN,
      chat.tools?.length ? TASK_INSTRUCTIONS : "",
    ]
      .filter(Boolean)
      .join("\n\n"),
    tools: chat.tools,
    hold: choice.hold,
    context: chat.context,
  };
}
