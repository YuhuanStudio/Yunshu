import { openSecure, useHttpsPort } from "./move-origin.ts";
import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { copyLabels } from "./copy-labels.ts";
import { useCallback, useEffect, useState } from "react";
import {
  Alert,
  Button,
  confirm,
  EmptyState,
  Input,
  StatusIndicator,
  Switch,
  Tag,
  Field,
  CopyField,
} from "@yuhuanowo/yunui";
import { CodeBlock } from "./LazyCodeBlock";
import { SettingRow, SettingsGroup } from "@yuhuanowo/yunui/patterns";
import { Plus } from "lucide-react";
import { ApiError, requestJson, type Connection } from "./api";
import { exposureOf, type Binds } from "./exposure.ts";
import {
  AdminError,
  getCors,
  getService,
  manualCommand,
  normaliseOrigin,
  patchCors,
  restartService,
  type CorsInfo,
  type RestartAccepted,
  type ServiceInfo,
} from "./admin-settings-api";
import { uptimeText } from "./footer-status";
import { t } from "./i18n/index.ts";
import { UnreadGroup } from "./settings/unread";

/** One-click restart (launchd only): confirm, then drain and kickstart. A 409 shows the manual command. */
export function RestartControl({
  connection,
  drainTimeoutS,
}: {
  connection: Connection;
  /** Shown in the confirmation when known. */
  drainTimeoutS?: number | null;
}) {
  const [state, setState] = useState<"idle" | "busy" | "done" | "failed">(
      "idle",
    ),
    [accepted, setAccepted] = useState<RestartAccepted | null>(null),
    [manual, setManual] = useState<string | null>(null);
  async function go() {
    const sure = await confirm({
      variant: "warning",
      title: t("service.restart.confirmTitle"),
      message:
        drainTimeoutS != null
          ? t("service.restart.confirmBody", { seconds: drainTimeoutS })
          : t("service.restart.confirmBodyUnknown"),
      confirmText: t("service.restart.confirm"),
      cancelText: t("settings.admin.cancel"),
    });
    if (!sure) return;
    setState("busy");
    try {
      setAccepted(await restartService(connection));
      setState("done");
    } catch (e) {
      const cmd = manualCommand(e);
      if (cmd) setManual(cmd);
      setState(cmd ? "idle" : "failed");
    }
  }
  return (
    <div className="space-y-2" data-testid="restart-control">
      <Button
        size="sm"
        variant="secondary"
        disabled={state === "busy" || state === "done"}
        onClick={() => void go()}
      >
        {t("service.restart.button")}
      </Button>
      {state === "done" && (
        <p role="status" className="text-xs text-muted-foreground">
          {t("service.restart.accepted", {
            count: accepted?.activeRequests ?? 0,
            seconds: accepted?.drainTimeoutS ?? 0,
          })}
        </p>
      )}
      {state === "failed" && (
        <p role="alert" className="text-xs text-error">
          {t("service.restart.failed")}
        </p>
      )}
      {manual && (
        <div className="space-y-1">
          <p role="alert" className="text-xs text-muted-foreground">
            {t("service.restart.notLaunchd")}
          </p>
          <Field label={t("service.restart.manual")}>
            <CopyField value={manual} labels={copyLabels()} />
          </Field>
        </div>
      )}
    </div>
  );
}

type Load<T> =
  | { state: "loading" }
  | { state: "ok"; data: T }
  | { state: "unsupported" | "denied" | "error" };

function useAdminLoad<T>(
  connection: Connection,
  fetcher: (c: Connection, s: AbortSignal) => Promise<T>,
) {
  const [load, setLoad] = useState<Load<T>>({ state: "loading" }),
    [tick, setTick] = useState(0);
  const keyEpoch = useAdminKeyEpoch();
  useEffect(() => {
    const controller = new AbortController();
    fetcher(connection, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setLoad({ state: "ok", data });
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
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [connection.baseUrl, connection.token, tick, keyEpoch]);
  const reload = useCallback(() => setTick((n) => n + 1), []);
  return [load, reload, setLoad] as const;
}

/** Why a section of the engine's service could not be read. */
function Unavailable({
  group,
  kind,
  baseUrl,
  onRetry,
}: {
  group: string;
  kind: "loading" | "unsupported" | "denied" | "error";
  baseUrl: string;
  onRetry: () => void;
}) {
  return (
    <UnreadGroup
      group={group}
      kind={kind}
      loading={t("service.loading")}
      title={
        kind === "loading" ? undefined : t(`service.unavailable.${kind}.title`)
      }
      description={
        kind === "loading"
          ? undefined
          : t(`service.unavailable.${kind}.description`)
      }
      baseUrl={baseUrl}
      onRetry={onRetry}
    />
  );
}

const Mono = ({ children }: { children: string }) => (
  <span className="break-all font-mono text-xs">{children}</span>
);

export function ServiceSection({ connection }: { connection: Connection }) {
  const [load, reload] = useAdminLoad<ServiceInfo>(connection, getService);
  return (
    <div
      id="settings-service"
      className="scroll-mt-4"
      data-testid="service-section"
    >
      {load.state === "ok" ? (
        <SettingsGroup
          title={t("service.title")}
          footer={t("service.description")}
          action={
            <Button size="xs" variant="ghost" onClick={reload}>
              {t("service.refresh")}
            </Button>
          }
        >
          <ServiceBody info={load.data} connection={connection} />
        </SettingsGroup>
      ) : (
        <Unavailable
          group={t("service.title")}
          kind={load.state}
          baseUrl={connection.baseUrl}
          onRetry={reload}
        />
      )}
    </div>
  );
}

function ServiceBody({
  info,
  connection,
}: {
  info: ServiceInfo;
  connection: Connection;
}) {
  const status = info.underLaunchd
    ? "online"
    : info.loaded
      ? "away"
      : "neutral";
  const label = info.underLaunchd
    ? t("service.state.managed")
    : info.loaded
      ? t("service.state.other")
      : info.installed
        ? t("service.state.stopped")
        : t("service.state.notInstalled");
  return (
    <div data-testid="service-body">
      <SettingRow
        title={t("service.row.status")}
        control={
          <StatusIndicator status={status} className="text-muted-foreground">
            {label}
          </StatusIndicator>
        }
      />
      <SettingRow
        divider={false}
        title={t("service.row.pid")}
        control={
          <span className="text-sm tabular-nums">{info.pid ?? "—"}</span>
        }
      />
      <SettingRow
        divider={false}
        title={t("service.row.uptime")}
        description={t("service.row.uptimeHelp")}
        control={
          <span className="text-sm tabular-nums">
            {info.uptimeS == null ? "—" : uptimeText(info.uptimeS)}
          </span>
        }
      />
      <SettingRow
        divider={false}
        title={t("service.row.version")}
        control={
          <span className="text-sm tabular-nums">{info.version || "—"}</span>
        }
      />
      <SettingRow
        divider={false}
        title={t("service.row.plist")}
        control={<Mono>{info.plist || "—"}</Mono>}
      />
      <SettingRow
        divider={false}
        title={t("service.row.log")}
        control={<Mono>{info.log || "—"}</Mono>}
      />
      {info.lastExitCode != null && info.lastExitCode !== 0 && (
        <SettingRow
          title={t("service.row.exit")}
          control={
            <span className="text-sm tabular-nums">{info.lastExitCode}</span>
          }
        />
      )}
      <div className="space-y-3 py-3">
        {info.underLaunchd ? (
          <>
            <RestartControl connection={connection} />
            <p className="text-xs text-muted-foreground">
              {t("service.restart.help")}
            </p>
          </>
        ) : (
          <div className="space-y-2">
            <p className="text-sm text-muted-foreground">
              {t("service.restart.notLaunchd")}
            </p>
            <Field label={t("service.restart.cli")}>
              <CopyField
                value={info.installed ? info.cli.restart : info.cli.install}
                labels={copyLabels()}
              />
            </Field>
          </div>
        )}
      </div>
    </div>
  );
}

// ── network (read-only) and CORS (editable) ─────────────────────────

/** The bind addresses the engine and the console process report; fields stay null when unread. */
function useBinds(connection: Connection): Binds {
  const [binds, setBinds] = useState<Binds>({ engine: null });
  useEffect(() => {
    const controller = new AbortController();
    const read = (path: string) =>
      requestJson<Record<string, unknown>>(connection, path, {
        signal: controller.signal,
        timeoutMs: 4000,
      });
    const bind = (body: Record<string, unknown>) =>
      typeof body.bind_host === "string" ? body.bind_host : null;
    void Promise.all([
      read("/yunshu/status").then(bind, () => null),
      // 404: no console process in front of this engine. Any other failure: it may be there, unheard.
      read("/yunshu/console").then(bind, (e: unknown) =>
        e instanceof ApiError && e.status === 404 ? undefined : null,
      ),
    ]).then(([engine, consoleBind]) => {
      if (!controller.signal.aborted)
        setBinds({ engine, console: consoleBind });
    });
    return () => controller.abort();
  }, [connection.baseUrl, connection.token]);
  return binds;
}

export function NetworkSection({ connection }: { connection: Connection }) {
  const binds = useBinds(connection);
  const tls = useHttpsPort();
  let host = "—",
    browserHost = "";
  try {
    const u = new URL(connection.baseUrl);
    host = u.host;
    browserHost = u.hostname;
  } catch {
    /* invalid address: the connection card reports it */
  }
  const scope = exposureOf(browserHost || "localhost", binds);
  const unsaid = t("service.network.bindUnknown");
  return (
    <div className="scroll-mt-4" data-testid="network-section">
      <SettingsGroup
        title={t("service.network.title")}
        footer={t("service.network.description")}
      >
        <SettingRow
          divider={false}
          title={t("service.network.address")}
          description={t("service.network.addressHelp")}
          control={<Mono>{host}</Mono>}
        />
        <SettingRow
          divider={false}
          title={t("service.network.exposure")}
          description={
            <>
              {t("service.network.exposureHelp")}{" "}
              {/* nothing reported is said once, at the right */}
              {(binds.engine != null || binds.console != null) && (
                <span data-testid="network-binds">
                  {t("service.network.engineBind", {
                    host: binds.engine ?? unsaid,
                  })}
                  {binds.console !== undefined &&
                    ` · ${t("service.network.consoleBind", { host: binds.console ?? unsaid })}`}
                </span>
              )}
            </>
          }
          control={
            <StatusIndicator
              status={
                scope === "lan"
                  ? "away"
                  : scope === "loopback"
                    ? "online"
                    : "neutral"
              }
              className="text-muted-foreground"
            >
              {scope === "lan"
                ? t("service.network.lan")
                : scope === "loopback"
                  ? t("service.network.loopback")
                  : t("service.network.unknown")}
            </StatusIndicator>
          }
        />
        {tls != null && (
          <SettingRow
            divider={false}
            title={t("service.network.https")}
            description={
              <>
                <span className="block py-0.5">
                  <Mono>{`https://${browserHost}:${tls}`}</Mono>
                </span>
                {t("service.network.httpsHelp")}{" "}
                {t("service.network.httpsScope")}
              </>
            }
            control={
              <span className="flex flex-wrap items-center justify-end gap-2">
                {!isSecureContext && (
                  <Button
                    size="sm"
                    onClick={() => openSecure(tls)}
                    data-testid="https-open"
                  >
                    {t("service.network.httpsOpen")}
                  </Button>
                )}
                <Button size="sm" variant="secondary" asChild>
                  <a href="authority.crt" download data-testid="https-install">
                    {t("service.network.httpsInstall")}
                  </a>
                </Button>
              </span>
            }
          />
        )}
        <div className="grid gap-4 py-3">
          {(
            [
              ["service.network.cmdLocal", "127.0.0.1"],
              ["service.network.cmdLan", "0.0.0.0"],
            ] as const
          ).map(([label, host]) => (
            <div key={host} className="min-w-0">
              <p className="mb-1.5 text-xs text-muted-foreground">{t(label)}</p>
              <CodeBlock language="bash">
                {`yunshu service install --force --host ${host} -m <model>`}
              </CodeBlock>
            </div>
          ))}
        </div>
        <p className="pb-3 text-xs text-muted-foreground">
          {t("service.network.lanWarning")}
        </p>
      </SettingsGroup>
    </div>
  );
}

export function CorsSection({ connection }: { connection: Connection }) {
  const [load, reload] = useAdminLoad<CorsInfo>(connection, getCors),
    [saved, setSaved] = useState(false);
  return (
    <div id="settings-cors" className="scroll-mt-4" data-testid="cors-section">
      {load.state === "ok" ? (
        <SettingsGroup
          title={t("service.cors.title")}
          footer={t("service.cors.description")}
        >
          <CorsEditor
            key={load.data.origins.join(",")}
            connection={connection}
            info={load.data}
            saved={saved}
            onSaved={() => {
              setSaved(true);
              reload();
            }}
          />
        </SettingsGroup>
      ) : (
        <Unavailable
          group={t("service.cors.title")}
          kind={load.state}
          baseUrl={connection.baseUrl}
          onRetry={reload}
        />
      )}
    </div>
  );
}

function CorsEditor({
  connection,
  info,
  saved,
  onSaved,
}: {
  connection: Connection;
  info: CorsInfo;
  saved: boolean;
  onSaved: () => void;
}) {
  const [origins, setOrigins] = useState(info.origins),
    [text, setText] = useState(""),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [failure, setFailure] = useState(""),
    [lastSaved, setLastSaved] = useState(""),
    [anyOk, setAnyOk] = useState(false);
  const wildcard = origins.includes("*");
  const dirty = origins.join(",") !== info.origins.join(",");
  function add() {
    const o = normaliseOrigin(text);
    if (!o) return setError(t("service.cors.invalid"));
    if ((o === "*" && origins.length) || (wildcard && o !== "*"))
      return setError(t("service.cors.mixed"));
    if (origins.includes(o)) return setError(t("service.cors.duplicate"));
    setOrigins([...origins, o]);
    setText("");
    setError("");
  }
  async function save(next: string[] | null) {
    setBusy(true);
    setFailure("");
    try {
      await patchCors(connection, next, anyOk);
      setLastSaved(origins.join(","));
      onSaved();
    } catch (e) {
      const invalid =
        e instanceof AdminError && typeof e.detail.invalid === "object"
          ? Object.keys(e.detail.invalid as object)
          : [];
      setFailure(
        invalid.length
          ? t("service.cors.rejected", { list: invalid.join(", ") })
          : e instanceof AdminError
            ? e.message
            : t("settings.admin.error.network"),
      );
    } finally {
      setBusy(false);
    }
  }
  const forced = info.source === "env" || info.source === "cli";
  return (
    <div className="space-y-4 py-3" data-testid="cors-editor">
      {forced && (
        <Alert variant="warning">
          {t("service.cors.forced", {
            source:
              info.source === "cli"
                ? t("service.cors.source.cli")
                : t("service.cors.source.env"),
          })}
        </Alert>
      )}
      {(wildcard || info.wildcard) && (
        <Alert variant="warning" title={t("service.cors.wildcardTitle")}>
          {t("service.cors.wildcardBody")}
        </Alert>
      )}
      {info.warnings.map((warning) => (
        // the engine sends finished sentences: said as they came
        <Alert key={warning} variant="warning">
          {warning}
        </Alert>
      ))}
      {info.requestOrigin && info.requestOriginAllowed != null && (
        <p className="text-xs text-muted-foreground">
          {info.requestOriginAllowed
            ? t("service.cors.thisAllowed", { origin: info.requestOrigin })
            : t("service.cors.thisBlocked", { origin: info.requestOrigin })}
        </p>
      )}
      <ul
        className="flex flex-wrap gap-2"
        aria-label={t("service.cors.listAria")}
        data-testid="cors-origins"
      >
        {origins.map((o) => (
          <li key={o}>
            <Tag
              className="font-mono"
              removeLabel={t("service.cors.remove", { origin: o })}
              onRemove={() => {
                setOrigins(origins.filter((x) => x !== o));
              }}
            >
              {o}
            </Tag>
          </li>
        ))}
        {!origins.length && (
          <li className="text-xs text-muted-foreground">
            {t("service.cors.none")}
          </li>
        )}
      </ul>
      <SettingRow
        stack={false}
        title={t("service.cors.credentials")}
        control={
          <span className="text-sm text-muted-foreground">
            {info.credentials ? t("service.cors.yes") : t("service.cors.no")}
          </span>
        }
      />
      <div className="flex flex-wrap items-start gap-2">
        <div className="min-w-0 flex-1 sm:max-w-sm">
          <Input
            aria-label={t("service.cors.add")}
            className="font-mono"
            value={text}
            placeholder="https://app.example.com"
            onChange={(e) => {
              setText(e.target.value);
              setError("");
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                add();
              }
            }}
          />
          {error && (
            <p role="alert" className="mt-1 text-xs text-error">
              {error}
            </p>
          )}
        </div>
        <Button
          size="sm"
          variant="secondary"
          type="button"
          onClick={add}
          disabled={!text.trim()}
        >
          <Plus size={13} />
          {t("service.cors.addButton")}
        </Button>
      </div>
      {wildcard && (
        <span className="flex items-center gap-2 text-xs text-muted-foreground">
          <Switch
            label={t("service.cors.confirmAny")}
            checked={anyOk}
            onCheckedChange={setAnyOk}
          />
          {t("service.cors.confirmAny")}
        </span>
      )}
      <div className="flex flex-wrap items-center gap-3">
        <Button
          size="sm"
          disabled={busy || !dirty || !origins.length || (wildcard && !anyOk)}
          title={
            wildcard && !anyOk ? t("service.cors.confirmAnyNeeded") : undefined
          }
          onClick={() => void save(origins)}
        >
          {t("service.cors.save")}
        </Button>
        <Button
          size="sm"
          variant="secondary"
          disabled={busy || info.source === "default"}
          title={
            info.source === "default"
              ? t("service.cors.alreadyDefault")
              : undefined
          }
          onClick={() => void save(null)}
        >
          {t("service.cors.reset")}
        </Button>
        {saved && (!dirty || origins.join(",") === lastSaved) && (
          <span role="status" className="text-xs text-muted-foreground">
            {t("service.cors.saved")}
          </span>
        )}
        {failure && (
          <span role="alert" className="text-xs text-error">
            {failure}
          </span>
        )}
      </div>
      <p className="text-xs text-muted-foreground">
        {t("service.cors.help", { default: info.default })}
      </p>
    </div>
  );
}
