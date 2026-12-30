import { useSyncExternalStore } from "react";
import type { Connection } from "./api";
import {
  dismissProblem,
  retryTalk,
  stopTalk,
  talk,
  talks,
  type TalkEnv,
} from "./group-talk-run.ts";
import { loadMcpEntries } from "./mcp-lazy";
import { supportsChat, type Model } from "./ui";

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
    return {
      pick: (wanted) =>
        models.find((m) => m.id === wanted)?.id ??
        models.find((m) => m.loaded && supportsChat(m))?.id,
      mcp,
      stream: (body, onDelta, signal) =>
        stream.streamCompletion(connection, body, onDelta, signal),
      describe: stream.describeStreamError,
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
