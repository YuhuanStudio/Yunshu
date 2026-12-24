import type { EngineStatus } from "./api.ts";
import { pauseReason } from "./health.ts";
import { tr } from "./i18n/index.ts";

/** What a pause means for the reader: whether a request is answered or refused. The engine's own reason is an internal name. */
export function pauseText(status: EngineStatus): string {
  const reason = pauseReason(status);
  // i18n-keys: overview.health.reason.
  return reason ? tr(`overview.health.reason.${reason.code}`, reason.vars) : "";
}
