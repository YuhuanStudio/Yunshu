import { useEffect, useState } from "react";
import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { ApiError, type Connection } from "./api.ts";

/** What was found last, so that going from page to page asks nobody again. */
let last = { key: "", denied: false };

/**
 * Whether the engine refuses this browser its engine pages. Asked once for all of them, when the first is opened and again
 * after a key: only a plain refusal counts, an engine that is away or older leaves each page to say so itself.
 */
export function useEngineDenied(connection: Connection, asked: boolean) {
  const epoch = useAdminKeyEpoch();
  const key = JSON.stringify([connection.baseUrl, connection.token, epoch]);
  const [, seen] = useState("");
  useEffect(() => {
    if (!asked || last.key === key) return;
    const controller = new AbortController();
    const found = (denied: boolean) => {
      if (controller.signal.aborted) return;
      last = { key, denied };
      seen(key + denied);
    };
    // awaited on its own: a `.then` on the import would report a refusal as a chunk that failed to load
    void (async () => {
      const { fetchLogs } = await import("./admin-logs-api.ts");
      try {
        await fetchLogs(connection, { limit: 1 }, controller.signal);
        found(false);
      } catch (e) {
        found(e instanceof ApiError && (e.status === 401 || e.status === 403));
      }
    })();
    return () => controller.abort();
  }, [asked, key]);
  return last.key === key && last.denied;
}
