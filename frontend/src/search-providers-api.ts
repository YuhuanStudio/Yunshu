import {
  AdminError,
  adminRequest,
  isRecord,
  patchConfig,
} from "./admin-settings-api.ts";
import type { Connection } from "./api.ts";

export interface ProviderHealth {
  requests: number | null;
  /** Calls today (local day); a paid provider stops at YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT. */
  today: number | null;
  successRate: number | null;
  latencyMs: number | null;
  lastError: string | null;
  /** What the source last said (`ok` or why not), its HTTP status, and whether a test by hand asked. */
  lastReason: string | null;
  lastStatus: number | null;
  lastTest: boolean;
  backoffSeconds: number | null;
}

export interface SearchProviderRow {
  id: string;
  label: string;
  keyless: boolean;
  keySetting: string | null;
  optinSetting: string | null;
  licence: string;
  note: string;
  configured: boolean;
  enabled: boolean;
  /** Named in YUNSHU_WEB_SEARCH_DISABLED. */
  disabled: boolean;
  active: boolean;
  health: ProviderHealth | null;
}

export interface SearchTestResult {
  ok: boolean;
  ms: number;
  rows: { title: string; url: string }[];
  error: string | null;
  reason: string | null;
  status: number | null;
  retryAfter: number | null;
}

const num = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) ? v : null;
const str = (v: unknown): string | null =>
  typeof v === "string" && v ? v : null;

/** The providers answer of the engine; a row without an id is dropped. */
export function parseProviders(payload: unknown): SearchProviderRow[] | null {
  if (!isRecord(payload) || !Array.isArray(payload.providers)) return null;
  const rows: SearchProviderRow[] = [];
  for (const raw of payload.providers) {
    if (!isRecord(raw) || typeof raw.id !== "string") continue;
    const h = isRecord(raw.health) ? raw.health : null;
    rows.push({
      id: raw.id,
      label: str(raw.label) ?? raw.id,
      keyless: raw.keyless === true,
      keySetting: str(raw.key_setting),
      optinSetting: str(raw.optin_setting),
      licence: str(raw.licence) ?? "",
      note: str(raw.note) ?? "",
      configured: raw.configured === true,
      enabled: raw.enabled !== false,
      disabled: raw.disabled === true,
      active: raw.active === true,
      health: h
        ? {
            requests: num(h.requests),
            today:
              h.day === new Date().toLocaleDateString("sv") ? num(h.today) : 0,
            successRate: num(h.success_rate),
            latencyMs: num(h.latency_ms),
            lastError: str(h.last_error),
            lastReason: str(h.last_reason),
            lastStatus: num(h.last_status),
            lastTest: h.last_test === true,
            backoffSeconds: num(h.backoff_seconds),
          }
        : null,
    });
  }
  return rows;
}

export async function getProviders(
  connection: Connection,
  signal?: AbortSignal,
): Promise<SearchProviderRow[]> {
  const payload = await adminRequest<unknown>(
    connection,
    "GET",
    "/yunshu/search/providers",
    undefined,
    signal,
  );
  const rows = parseProviders(payload);
  if (!rows) throw new AdminError(200, "shape", "");
  return rows;
}

export async function testProvider(
  connection: Connection,
  provider: string,
  query: string,
): Promise<SearchTestResult> {
  const p = await adminRequest<unknown>(
    connection,
    "POST",
    "/yunshu/search/test",
    {
      provider,
      query,
    },
  );
  const r = isRecord(p) ? p : {};
  return {
    ok: r.ok === true,
    ms: num(r.ms) ?? 0,
    rows: Array.isArray(r.rows)
      ? r.rows.flatMap((x) =>
          isRecord(x) && typeof x.url === "string"
            ? [{ title: str(x.title) ?? x.url, url: x.url }]
            : [],
        )
      : [],
    error: str(r.error),
    reason: str(r.reason),
    status: num(r.status),
    retryAfter: num(r.retry_after),
  };
}

/** The `YUNSHU_WEB_SEARCH_DISABLED` value after switching `id` on or off (null resets the setting). */
export function disabledAfter(
  rows: readonly SearchProviderRow[],
  id: string,
  enabled: boolean,
): string | null {
  const off = new Set(rows.filter((r) => r.disabled).map((r) => r.id));
  if (enabled) off.delete(id);
  else off.add(id);
  return off.size ? [...off].sort().join(",") : null;
}

export function setProviderEnabled(
  connection: Connection,
  rows: readonly SearchProviderRow[],
  id: string,
  enabled: boolean,
) {
  const row = rows.find((r) => r.id === id);
  return patchConfig(connection, {
    YUNSHU_WEB_SEARCH_DISABLED: disabledAfter(rows, id, enabled),
    // An opt-in source (Mwmbl, DuckDuckGo): switching it on is the opt-in.
    ...(row?.optinSetting && enabled ? { [row.optinSetting]: true } : {}),
  });
}

/**
 * The switches of one list share one setting. Each write is computed from what the switches say now
 * (not from the last load) and sent after the one before it.
 */
export function providerToggles(
  connection: Connection,
  loaded: readonly SearchProviderRow[],
  write = setProviderEnabled,
) {
  let rows = loaded;
  let queue: Promise<unknown> = Promise.resolve();
  return (id: string, enabled: boolean) => {
    const before = rows;
    rows = rows.map((r) =>
      r.id === id ? { ...r, enabled, disabled: !enabled } : r,
    );
    const sent = queue.then(() => write(connection, before, id, enabled));
    queue = sent.catch(() => undefined);
    return sent;
  };
}

export function setProviderKey(
  connection: Connection,
  settingName: string,
  key: string | null,
) {
  return patchConfig(connection, { [settingName]: key });
}
