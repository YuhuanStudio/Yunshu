import { useSyncExternalStore } from "react";
import { ApiError, cancelRequest, type Connection } from "./api";
import { canSee } from "./model-capabilities.ts";
import {
  dismissProblem,
  retryTalk,
  stopTalk,
  talk,
  talks,
  type TalkEnv,
} from "./group-talk-run.ts";
import { sayGone } from "./default-gone.ts";
import { modelFor } from "./default-models.ts";
import { drawPicture } from "./group-draw.ts";
import { currentCards } from "./model-takes.ts";
import { loadMcpEntries } from "./mcp-lazy";
import { type Model } from "./ui";
import { randomId } from "./secure-context.ts";

/** One room's members answering: who speaks now, what went wrong, and how to start or stop them. */
export function useGroupTalk(
  id: string,
  connection: Connection,
  models: readonly Model[],
  mcp: string[],
) {
  const state = useSyncExternalStore(talks.subscribe, () => talks.get()[id]);
  const env = async (): Promise<TalkEnv> => {
    const stream = await import("./stream");
    const chosen = (task: "chat" | "draw", here?: string) => {
      const { model, gone } = modelFor(
        connection.baseUrl,
        task,
        models,
        currentCards(),
        { here },
      );
      // a member's own model is not replaced by another when it is gone
      const lost = here && model && model.id !== here ? here : gone;
      if (lost) sayGone(lost);
      return lost ? undefined : model?.id;
    };
    return {
      pick: (wanted) => chosen("chat", wanted),
      sees: (id) => {
        const model = models.find((m) => m.id === id);
        return !!model && canSee(model);
      },
      drawer: (wanted) => chosen("draw", wanted),
      draw: (id, prompt, onStep, signal) =>
        drawPicture(
          connection,
          models.find((m) => m.id === id)!,
          prompt,
          {
            signal,
            onStep,
          },
        ),
      keepWork: async (id, url, prompt, model) => {
        const { keepImage } = await import("./chat/keep-image.ts");
        await keepImage({ id, status: "done", prompt, url }, model);
      },
      mcp,
      stream: (body, onDelta, signal) => {
        // a dropped connection alone leaves the engine writing for whoever comes back
        const id = randomId();
        const stop = () =>
          void cancelRequest(connection, id, { timeoutMs: 5000 }).catch(
            () => {},
          );
        signal.addEventListener("abort", stop, { once: true });
        return stream
          .streamCompletion(connection, body, onDelta, signal, "chat", id)
          .finally(() => signal.removeEventListener("abort", stop));
      },
      // the image route fails as an ApiError, which already has its own sentence
      describe: (e) =>
        e instanceof ApiError
          ? {
              message: e.publicMessage,
              ...(typeof e.detail === "string" ? { detail: e.detail } : {}),
            }
          : stream.describeStreamError(e),
      loadTools: loadMcpEntries,
    };
  };
  return {
    live: state?.live,
    problem: state?.problem,
    talk: () => void env().then((e) => talk(id, e)),
    retry: () => void env().then((e) => retryTalk(id, e)),
    stop: () => stopTalk(id),
    discard: () => stopTalk(id, { drop: true }),
    clear: () => dismissProblem(id),
  };
}
