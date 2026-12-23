import { cancelRequest, fetchStatus } from "./api.ts";
import type { Connection, EngineStatus, RequestRow } from "./api.ts";
import { unloadImpact } from "./model-impact.ts";

/** The requests running on any of `ids`, as the engine reports them now. */
export const runningOn = (
  status: EngineStatus | null,
  ids: readonly string[],
): RequestRow[] => ids.flatMap((id) => unloadImpact(status, id).rows);

/**
 * Resolves once nothing runs on the models. With `interrupt` the running requests are cancelled
 * first (and any that arrive meanwhile); without it they finish on their own. An abort rejects.
 */
export async function drain(
  connection: Connection,
  ids: readonly string[],
  interrupt: boolean,
  signal: AbortSignal,
  onLeft: (n: number) => void,
  everyMs = 1000,
): Promise<void> {
  for (;;) {
    signal.throwIfAborted();
    const rows = runningOn(await fetchStatus(connection, { signal }), ids);
    if (!rows.length) return;
    onLeft(rows.length);
    // a request that just ended refuses the cancel: the next look settles it
    if (interrupt)
      await Promise.allSettled(
        rows.map((r) => cancelRequest(connection, r.request_id, { signal })),
      );
    await new Promise((resolve) => setTimeout(resolve, everyMs));
  }
}
