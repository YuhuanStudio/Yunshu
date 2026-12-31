import { RecordList, RecordRow } from "@yuhuanowo/yunui/patterns";
import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { Suspense } from "react";
import { lazyPart } from "./lazy-page";
const LocalProviderIcon = lazyPart(() => import("./LocalProviderIcon"));
import { useEffect, useMemo, useState } from "react";
import { Badge, Button, Input, PasswordInput, Switch } from "@yuhuanowo/yunui";
import {
  AdminError,
  summarizePatch,
  type PatchResult,
} from "./admin-settings-api";
import type { Connection } from "./api";
import { t } from "./i18n/index.ts";
import {
  getProviders,
  providerToggles,
  setProviderKey,
  testProvider,
  type SearchProviderRow,
  type SearchTestResult,
} from "./search-providers-api";
import { SettingsGroup } from "@yuhuanowo/yunui/patterns";
import { UnreadGroup } from "./settings/unread";
import { number } from "./i18n/format.ts";

type Load =
  | { state: "loading" }
  | { state: "ok"; rows: SearchProviderRow[] }
  | { state: "unsupported" | "denied" | "error" };

const REASONS = [
  "ok",
  "human_check",
  "throttled",
  "cooling_down",
  "timeout",
  "network",
  "layout",
  "http",
  "no_results",
] as const;

/** One source's answer in the reader's language, with the HTTP status when there was one. */
function reasonText(
  reason: string | null,
  status: number | null,
  seconds: number | null = null,
): string {
  const known = REASONS.find((r) => r === reason);
  const text = known
    ? // i18n-keys: service.search.reason.
      t(`service.search.reason.${known}`, {
        s: number(Math.ceil(seconds ?? 0)),
      })
    : (reason ?? "-");
  return status ? `${text} (HTTP ${status})` : text;
}

function healthLine(row: SearchProviderRow): string {
  const h = row.health;
  if (!h) return t("settings.search.healthNone");
  const parts = h.requests
    ? [
        t("settings.search.health", {
          n: h.requests,
          rate:
            h.successRate == null ? "-" : `${Math.round(h.successRate * 100)}%`,
          ms: Math.round(h.latencyMs ?? 0),
        }),
      ]
    : [t("settings.search.healthNone")];
  if (h.requests && h.today != null)
    parts.push(t("settings.search.today", { n: number(h.today) }));
  if (h.lastReason)
    parts.push(
      t(h.lastTest ? "service.search.lastTest" : "service.search.lastAnswer", {
        what: reasonText(h.lastReason, h.lastStatus),
      }),
    );
  if (h.backoffSeconds && h.backoffSeconds > 0)
    parts.push(
      t("settings.search.backoff", { s: number(Math.ceil(h.backoffSeconds)) }),
    );
  return parts.join(" · ");
}

function ProviderRow({
  connection,
  row,
  toggle,
  onChanged,
}: {
  connection: Connection;
  row: SearchProviderRow;
  toggle: (id: string, enabled: boolean) => Promise<PatchResult>;
  onChanged: () => void;
}) {
  const [key, setKey] = useState(""),
    [busy, setBusy] = useState(false),
    [note, setNote] = useState(""),
    [test, setTest] = useState<SearchTestResult | "running" | null>(null);
  async function write(action: () => Promise<PatchResult | void>, ok = "") {
    setBusy(true);
    setNote("");
    try {
      const result = await action();
      // a setting that only takes effect after a restart (or that an environment value overrides) is said so
      const sum = result ? summarizePatch(result) : null;
      setNote(
        sum?.needsRestart.length
          ? t("settings.search.needsRestart")
          : sum?.overridden.length
            ? t("settings.search.overridden")
            : ok,
      );
      onChanged();
    } catch {
      setNote(t("settings.search.saveFailed"));
    } finally {
      setBusy(false);
    }
  }
  async function runTest() {
    setTest("running");
    try {
      setTest(await testProvider(connection, row.id, "Taipei weather"));
    } catch {
      setTest({
        ok: false,
        ms: 0,
        rows: [],
        error: "request",
        reason: null,
        status: null,
        retryAfter: null,
      });
    }
    onChanged();
  }
  return (
    <RecordRow
      data-testid={`search-provider-${row.id}`}
      icon={
        <Suspense fallback={null}>
          <LocalProviderIcon id={row.id} />
        </Suspense>
      }
      title={row.label}
      badges={
        <>
          <Badge>
            {row.keyless
              ? t("settings.search.keyless")
              : t("settings.search.keyed")}
          </Badge>
          <Badge variant={row.active ? "success" : "outline"}>
            {row.active
              ? t("settings.search.active")
              : t("settings.search.inactive")}
          </Badge>
        </>
      }
      description={row.licence}
      actions={
        <div className="flex items-center gap-3">
          <Button
            size="sm"
            variant="secondary"
            disabled={busy || test === "running" || !row.configured}
            onClick={() => void runTest()}
          >
            {test === "running"
              ? t("settings.search.testing")
              : t("settings.search.test")}
          </Button>
          <Switch
            label={t("settings.search.enabled")}
            checked={row.enabled && row.configured}
            disabled={busy || !row.configured}
            onCheckedChange={(on) => void write(() => toggle(row.id, on))}
          />
        </div>
      }
    >
      <div className="px-3 ps-[2.375rem]">
        <div className="pb-1 text-2xs text-muted-foreground">
          <span className="block" data-testid="search-health">
            {healthLine(row)}
          </span>
          {row.id === "ddg_html" && (
            <span className="block">{t("service.search.ddgNote")}</span>
          )}
          {row.id === "mwmbl" && (
            <span className="block">{t("settings.search.mwmblNote")}</span>
          )}
          {row.disabled && (
            <span className="block text-warning">
              {t("settings.search.disabledByEnv")}
            </span>
          )}
        </div>
        {row.keySetting && !row.configured && (
          <p className="pb-1 text-xs text-muted-foreground">
            {row.keySetting.endsWith("_URL")
              ? t("settings.search.needsUrl")
              : t("settings.search.needsKey")}
          </p>
        )}
        {row.keySetting && (
          <div className="flex flex-col gap-2 pb-3 sm:flex-row sm:items-center">
            {row.keySetting.endsWith("_URL") ? (
              <Input
                className="w-full font-mono sm:w-72"
                autoComplete="off"
                aria-label={`${row.label} ${t("settings.search.url")}`}
                value={key}
                onChange={(e) => setKey(e.target.value)}
                placeholder="http://127.0.0.1:8080"
              />
            ) : (
              <PasswordInput
                className="w-full sm:w-72"
                autoComplete="off"
                aria-label={`${row.label} ${t("settings.search.key")}`}
                value={key}
                onChange={(e) => setKey(e.target.value)}
                placeholder={
                  row.configured
                    ? t("settings.search.keySet")
                    : t("settings.search.key")
                }
                labels={{
                  show: t("settings.connection.showToken"),
                  hide: t("settings.connection.hideToken"),
                }}
              />
            )}
            <Button
              size="sm"
              disabled={busy || !key.trim()}
              onClick={() =>
                void write(async () => {
                  await setProviderKey(connection, row.keySetting!, key.trim());
                  setKey("");
                }, t("settings.search.keySaved"))
              }
            >
              {t("settings.search.keySave")}
            </Button>
            {row.configured && (
              <Button
                size="sm"
                variant="ghost"
                disabled={busy}
                onClick={() =>
                  void write(() =>
                    setProviderKey(connection, row.keySetting!, null),
                  )
                }
              >
                {t("settings.search.keyClear")}
              </Button>
            )}
          </div>
        )}
        <div aria-live="polite" className="pb-2 text-xs">
          {note && <p className="text-muted-foreground">{note}</p>}
          {test && test !== "running" && (
            <p
              className={test.ok ? "text-success" : "text-error"}
              data-testid="search-test-result"
            >
              {test.ok
                ? t("settings.search.testOk", {
                    n: test.rows.length,
                    ms: test.ms,
                  })
                : t("settings.search.testFail", {
                    error: reasonText(
                      test.reason ?? test.error,
                      test.status,
                      test.retryAfter,
                    ),
                  })}
            </p>
          )}
        </div>
      </div>
    </RecordRow>
  );
}

export function SearchProviders({ connection }: { connection: Connection }) {
  const [load, setLoad] = useState<Load>({ state: "loading" }),
    [tick, setTick] = useState(0);
  const keyEpoch = useAdminKeyEpoch();
  useEffect(() => {
    const controller = new AbortController();
    getProviders(connection, controller.signal)
      .then((rows) => {
        if (!controller.signal.aborted) setLoad({ state: "ok", rows });
      })
      .catch((e) => {
        if (controller.signal.aborted) return;
        setLoad({
          state:
            e instanceof AdminError
              ? e.unsupported
                ? "unsupported"
                : e.denied
                  ? "denied"
                  : "error"
              : "error",
        });
      });
    return () => controller.abort();
  }, [connection, tick, keyEpoch]);
  const rows = load.state === "ok" ? load.rows : undefined;
  const toggle = useMemo(
    () => providerToggles(connection, rows ?? []),
    [connection, rows],
  );
  return (
    <div
      id="settings-search"
      className="scroll-mt-4"
      data-testid="search-providers"
    >
      {load.state === "ok" ? (
        <SettingsGroup
          title={t("settings.search.title")}
          footer={t("settings.search.description")}
        >
          <RecordList className="-mx-3 my-1">
            {load.rows.map((row) => (
              <ProviderRow
                key={row.id}
                connection={connection}
                row={row}
                toggle={toggle}
                onChanged={() => setTick((n) => n + 1)}
              />
            ))}
          </RecordList>
        </SettingsGroup>
      ) : (
        <UnreadGroup
          group={t("settings.search.title")}
          kind={load.state}
          loading={t("settings.search.loading")}
          title={
            load.state === "loading"
              ? undefined
              : t(`service.unavailable.${load.state}.title`)
          }
          description={
            load.state === "loading"
              ? undefined
              : t(`service.unavailable.${load.state}.description`)
          }
          baseUrl={connection.baseUrl}
          onRetry={() => setTick((n) => n + 1)}
        />
      )}
    </div>
  );
}
