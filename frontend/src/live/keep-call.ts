/** A call whose chat is not open any more (or that had none) is kept as a chat of its own. */
import { toast } from "@yuhuanowo/yunui";
import { t } from "../i18n/index.ts";
import { writeLibraryChanges } from "../library-store.ts";
import { newId, titleOf } from "../playground-library.ts";
import type { LiveTurn } from "./live-session";

export async function keepCall(
  baseUrl: string,
  model: string,
  turns: readonly LiveTurn[],
) {
  if (!turns.length) return;
  const at = Date.now();
  const messages = turns.map((x) => ({
    id: newId(),
    role: x.role,
    content: x.text,
    model,
    at,
    ...(x.cut ? { incomplete: true } : {}),
  }));
  const written = await writeLibraryChanges(
    baseUrl,
    {
      putHistory: [
        { id: newId(), title: titleOf(messages), at, model, messages },
      ],
      deleteHistory: [],
      putPresets: [],
      deletePresets: [],
    },
    new Map(),
  );
  if (!written) return void toast.error(t("studio.live.notKept"));
  // an open chat page reads its list again
  const channel = new BroadcastChannel(`yunshu-playground:${baseUrl}`);
  channel.postMessage("changed");
  channel.close();
  toast.info(t("studio.live.kept"));
}
