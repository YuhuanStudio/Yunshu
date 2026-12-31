import { EmptyState } from "@yuhuanowo/yunui";
import { LockKeyhole } from "lucide-react";
import { useEffect, useState } from "react";
import { AdminKeyButton } from "./AdminKeyButton.tsx";
import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { fetchLogs } from "./admin-logs-api.ts";
import { ApiError, type Connection } from "./api.ts";
import { t } from "./i18n/index.ts";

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
    fetchLogs(connection, { limit: 1 }, controller.signal).then(
      () => found(false),
      (e: unknown) =>
        found(e instanceof ApiError && (e.status === 401 || e.status === 403)),
    );
    return () => controller.abort();
  }, [asked, key]);
  return last.key === key && last.denied;
}

/** The one place where the engine's pages ask for the admin key. */
export function EngineGate({ baseUrl }: { baseUrl: string }) {
  return (
    <div data-testid="engine-gate">
      <EmptyState
        icon={<LockKeyhole />}
        title={t("shell.engine.gate.title")}
        description={t("shell.engine.gate.body")}
        action={<AdminKeyButton baseUrl={baseUrl} />}
      />
    </div>
  );
}
