import { useEffect, useMemo, useState } from "react";
import {
  Card,
  Presence,
  Switch,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
} from "@yuhuanowo/yunui";
import { Bug } from "lucide-react";
import { t, useLocale } from "./i18n/index.ts";
import { ApiError, type Connection } from "./api";
import { requestServerJson } from "./management-api";
import type { Row } from "./RequestTrace";
import {
  anyDiffers,
  compareRequest,
  parseInFlight,
  type DebugInFlight,
} from "./observe-compare";
import { IDBadge } from "@yuhuanowo/yunui/model";
import { ENTITY_CELL, Hanging, NUM_CELL, TABLE_CLASS } from "./table-parts";

const KEY = "yunshu.requests.debugData";

function stored(): boolean | null {
  try {
    const v = window.localStorage.getItem(KEY);
    return v === null ? null : v === "1";
  } catch {
    return null;
  }
}

/**
 * Debug data: for each in-flight request, what the engine's /debug/requests says (phase, prefill progress,
 * generated tokens, admit / first-token times) next to what this page displays. On by default when the
 * engine reports observe mode; the lead uses it to supervise instead of trusting either side alone.
 */
/** The comparison marks a missing value with "-" or an empty string. */
const emptyValue = (v: string) => v === "" || v === "-";

export function ObservePanel({
  rows,
  connection,
  observe,
  updatedAt,
}: {
  rows: readonly Row[];
  connection: Connection;
  observe: boolean;
  /** When the page last read /v1/yunshu/status (ms since epoch). */
  updatedAt: number | null;
}) {
  useLocale();
  const [pref, setPref] = useState<boolean | null>(stored),
    open = pref ?? observe;
  const [debug, setDebug] = useState<DebugInFlight[] | null>(null),
    [error, setError] = useState<string | null>(null),
    [sampledAt, setSampledAt] = useState<number | null>(null);
  const toggle = (value: boolean) => {
    setPref(value);
    try {
      window.localStorage.setItem(KEY, value ? "1" : "0");
    } catch {
      /* per-viewer convenience only */
    }
  };
  // Read /debug/requests right after each status update, so the two sides are one moment apart.
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    void (async () => {
      try {
        const body = await requestServerJson(connection, "/debug/requests", {
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        setDebug(parseInFlight(body));
        setSampledAt(Date.now());
        setError(null);
      } catch (e) {
        if (controller.signal.aborted) return;
        setDebug(null);
        setError(
          e instanceof ApiError && e.status === 404
            ? t("requests.debug.off")
            : e instanceof ApiError
              ? `HTTP ${e.status}`
              : t("requests.debug.failed"),
        );
      }
    })();
    return () => controller.abort();
  }, [open, connection.baseUrl, connection.token, updatedAt]);
  const live = useMemo(
    () => rows.filter((r) => r.phase !== "complete"),
    [rows],
  );
  // Nothing to compare: the header says so and the card is that one line.
  const quiet = open && !error && live.length === 0;
  const byId = useMemo(
    () => new Map((debug ?? []).map((d) => [d.request_id, d])),
    [debug],
  );
  const skewS =
    sampledAt != null && updatedAt != null
      ? Math.abs(sampledAt - updatedAt) / 1000
      : 0;
  const labels = {
    phase: t("requests.debug.col.phase"),
    prefill: t("requests.debug.col.prefill"),
    tokens: t("requests.debug.col.tokens"),
    admit: t("requests.debug.col.admit"),
    prefillStart: t("requests.debug.col.prefillStart"),
    first: t("requests.debug.col.first"),
  } as const;
  return (
    <Card data-testid="observe-panel" className="space-y-3 px-4 py-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Bug size={16} aria-hidden />
          <h2 className="text-base font-semibold">
            {t("requests.debug.title")}
          </h2>
          {observe && (
            <span
              data-testid="observe-badge"
              className="rounded-full border px-2 py-0.5 text-xs text-muted-foreground"
            >
              {t("requests.debug.observe")}
            </span>
          )}
          {quiet && (
            <span className="text-xs text-muted-foreground max-sm:sr-only">
              {t("requests.debug.emptyTitle")}
            </span>
          )}
        </div>
        <label className="flex items-center gap-2 text-sm">
          <Switch
            checked={open}
            onCheckedChange={toggle}
            aria-label={t("requests.debug.toggle")}
            data-testid="observe-toggle"
          />
          {t("requests.debug.toggle")}
        </label>
      </div>
      <Presence show={open && !quiet}>
        <p className="mb-2 text-xs text-muted-foreground">
          {t("requests.debug.help")}
        </p>
        {error ? (
          <p role="status" className="text-sm text-warning">
            {error}
          </p>
        ) : (
          <Table
            scrollLabel={t("requests.debug.title")}
            className={TABLE_CLASS}
          >
            <Thead>
              <Tr>
                <Th className="w-full">{t("requests.debug.col.id")}</Th>
                {(Object.keys(labels) as (keyof typeof labels)[]).map((k) => (
                  <Th
                    key={k}
                    align="right"
                    className={`w-[1%] whitespace-nowrap ${
                      k === "phase" || k === "tokens"
                        ? ""
                        : "hidden md:table-cell"
                    }`}
                  >
                    {labels[k]}
                  </Th>
                ))}
              </Tr>
            </Thead>
            <Tbody>
              {live.map((row) => {
                const cells = compareRequest(row, byId.get(row.id), skewS);
                const bad = anyDiffers(cells);
                return (
                  <Tr
                    key={row.id}
                    data-testid="observe-row"
                    data-differs={bad ? "true" : "false"}
                  >
                    <Td className={ENTITY_CELL} title={row.id}>
                      <div className="max-w-[16rem]">
                        <IDBadge text={row.id.slice(-10)} truncate />
                      </div>
                    </Td>
                    {cells.map((c) => (
                      <Td
                        key={c.key}
                        data-state={c.state}
                        className={`${c.key === "phase" || c.key === "tokens" ? "" : "hidden md:table-cell"} ${NUM_CELL} text-xs ${c.state === "differs" ? "text-destructive" : c.state === "missing" ? "text-muted-foreground" : ""}`}
                      >
                        <span
                          title={`${t("requests.debug.ui")} / ${t("requests.debug.engine")}`}
                        >
                          {emptyValue(c.ui) && emptyValue(c.debug) ? (
                            // nothing on either side: one dash, the console's empty-cell convention
                            <span className="text-muted-foreground">—</span>
                          ) : (
                            <>
                              {emptyValue(c.ui) ? "—" : c.ui}
                              <span className="text-muted-foreground">
                                {" / "}
                                {emptyValue(c.debug) ? "—" : c.debug}
                              </span>
                            </>
                          )}
                        </span>
                      </Td>
                    ))}
                  </Tr>
                );
              })}
            </Tbody>
          </Table>
        )}
      </Presence>
    </Card>
  );
}
