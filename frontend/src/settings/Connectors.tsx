import { useCallback, useContext, useEffect, useState } from "react";
import {
  Alert,
  Button,
  Card,
  CardContent,
  CardFooter,
  CardHeader,
  CardTitle,
  Field,
  IconTile,
  Input,
  Spinner,
  StatusIndicator,
  Switch,
  confirm,
} from "@yuhuanowo/yunui";
import { SettingRow, SettingsGroup } from "@yuhuanowo/yunui/patterns";
import { ArrowLeft, ChevronRight } from "lucide-react";
import { useAdminKeyEpoch } from "../admin-key-hook.ts";
import { AdminError } from "../admin-settings-api";
import type { Connection } from "../api";
import { t, tr, useLocale } from "../i18n/index.ts";
import LocalProviderIcon from "../LocalProviderIcon";
import {
  addServer,
  beginSignIn,
  cancelSignIn,
  finishSignIn,
  isWebAddress,
  listServers,
  patchServer,
  reconnectServer,
  removeServer,
  signInState,
  type McpServer,
  type McpSignInAttempt,
} from "../mcp-api";
import { CONNECTORS } from "./connector-list.ts";
import { SettingsEngine } from "./live";
import { FormDialog, PageTitle } from "./shared";
import { Unread } from "./unread";

type Service = (typeof CONNECTORS)[number];
type Phase = "loading" | "ok" | "denied" | "unsupported" | "error";
type At = "off" | "going" | "on" | "paused" | "bad";

/** YunUI carries no mark for these: their initial stands on a tile. */
const NO_MARK = new Set(["atlassian", "canva", "supabase"]);
const TONE = {
  off: "offline",
  going: "away",
  on: "online",
  paused: "neutral",
  bad: "busy",
} as const;

function Logo({ id, name, size }: { id: string; name: string; size: number }) {
  return (
    <span
      aria-hidden="true"
      className="inline-flex shrink-0 items-center justify-center"
      style={{ width: size, height: size }}
    >
      {NO_MARK.has(id) ? (
        <IconTile size={size}>{name[0]}</IconTile>
      ) : (
        <LocalProviderIcon id={id} size={size} />
      )}
    </span>
  );
}
// i18n-keys: providers.connectors.about.
const about = (id: string) => tr(`providers.connectors.about.${id}`);
// i18n-keys: providers.connectors.state.
const state = (at: At) => tr(`providers.connectors.state.${at}`);

const at = (server: McpServer | undefined, going: boolean): At => {
  if (going) return "going";
  if (!server || server.state === "auth_required") return "off";
  if (!server.enabled || server.state === "disabled") return "paused";
  if (server.state === "connecting") return "going";
  return server.state === "connected" ? "on" : "bad";
};

const words = (e: unknown) =>
  e instanceof AdminError ? e.message : t("settings.admin.error.network");

/** The engine's MCP servers, as the cards of the services they belong to. */
function useConnectors(connection: Connection) {
  const epoch = useAdminKeyEpoch();
  const [servers, setServers] = useState<McpServer[]>([]);
  const [phase, setPhase] = useState<Phase>("loading");
  const [tick, setTick] = useState(0);
  const [signing, setSigning] = useState<
    Record<string, McpSignInAttempt | null>
  >({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const refresh = useCallback(() => setTick((n) => n + 1), []);
  useEffect(() => {
    const controller = new AbortController();
    listServers(connection, controller.signal).then(
      (list) => {
        if (controller.signal.aborted) return;
        setServers(list);
        setPhase("ok");
      },
      (e: unknown) => {
        if (controller.signal.aborted) return;
        setPhase(
          e instanceof AdminError
            ? e.denied
              ? "denied"
              : e.unsupported
                ? "unsupported"
                : "error"
            : "error",
        );
      },
    );
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, tick, epoch]);
  const serverOf = (s: Service) =>
    servers.find((x) => x.url.toLowerCase().includes(s[3]));
  const forget = (id: string) =>
    setSigning((now) => {
      const { [id]: _, ...rest } = now;
      return rest;
    });
  // a sign-in under way, or a server still connecting, is asked about again
  const waiting = Object.values(signing).some(Boolean);
  const connecting = servers.some((s) => s.state === "connecting");
  useEffect(() => {
    if (!waiting && !connecting) return;
    const timer = setTimeout(() => {
      for (const s of CONNECTORS) {
        const attempt = signing[s[0]];
        const server = serverOf(s);
        if (attempt && server)
          signInState(connection, server.name, attempt.id).then(
            (answer) => {
              if (answer !== "waiting") forget(s[0]);
              refresh();
            },
            () => undefined,
          );
      }
      refresh();
    }, 3000);
    return () => clearTimeout(timer);
  }, [waiting, connecting, tick, signing]);

  async function act(id: string, run: () => Promise<void>) {
    setErrors((now) => ({ ...now, [id]: "" }));
    try {
      await run();
    } catch (e) {
      setErrors((now) => ({ ...now, [id]: words(e) }));
    }
    refresh();
  }

  return {
    phase,
    signing,
    errors,
    serverOf,
    refresh,
    /** Adds the service's server and opens its sign-in page in the browser. */
    connect: (s: Service) =>
      act(s[0], async () => {
        const name = serverOf(s)?.name ?? s[0];
        if (!serverOf(s)) await addServer(connection, name, s[2], []);
        setSigning((now) => ({ ...now, [s[0]]: null }));
        try {
          const made = await beginSignIn(connection, name);
          if (!isWebAddress(made.url)) throw new AdminError(0, "", "invalid");
          setSigning((now) => ({ ...now, [s[0]]: made }));
          window.open(made.url, "_blank", "noopener");
        } catch (e) {
          forget(s[0]);
          throw e;
        }
      }),
    cancel: (s: Service) =>
      act(s[0], async () => {
        const attempt = signing[s[0]];
        const server = serverOf(s);
        forget(s[0]);
        if (attempt && server)
          await cancelSignIn(connection, server.name, attempt.id);
      }),
    finish: (s: Service, address: string) =>
      act(s[0], async () => {
        const attempt = signing[s[0]];
        const server = serverOf(s);
        if (!attempt || !server) return;
        await finishSignIn(connection, server.name, attempt.id, address);
        forget(s[0]);
      }),
    change: (s: Service, next: Parameters<typeof patchServer>[2]) =>
      act(s[0], () => patchServer(connection, serverOf(s)!.name, next)),
    reconnect: (s: Service) =>
      act(s[0], () => reconnectServer(connection, serverOf(s)!.name)),
    disconnect: (s: Service) =>
      act(s[0], () => removeServer(connection, serverOf(s)!.name)),
  };
}

export default function Connectors() {
  useLocale();
  const connection = useContext(SettingsEngine)!.connection;
  const mcp = useConnectors(connection);
  const [open, setOpen] = useState<string | null>(null);
  // the address the browser ended on, for a sign-in done on another machine
  const [pasting, setPasting] = useState<Service | null>(null);
  const [address, setAddress] = useState("");
  const look = (s: Service) => {
    const server = mcp.serverOf(s);
    return { s, server, at: at(server, s[0] in mcp.signing) };
  };
  const all = CONNECTORS.map(look);
  const mine = all.filter((x) => ["on", "paused", "bad"].includes(x.at));
  const rest = all.filter((x) => ["off", "going"].includes(x.at));
  const shown = mine.find((x) => x.s[0] === open);
  if (shown?.server)
    return (
      <Detail
        service={shown.s}
        server={shown.server}
        at={shown.at}
        error={mcp.errors[shown.s[0]]}
        back={() => setOpen(null)}
        mcp={mcp}
      />
    );
  const card = ({ s, at: where }: (typeof all)[number]) => {
    const [id, name] = s;
    const inside = where !== "off" && where !== "going";
    const attempt = mcp.signing[id];
    return (
      <Card
        key={id}
        hover={inside}
        className="relative flex h-full flex-col"
        data-testid={`connector-${id}`}
      >
        <CardHeader>
          <div className="flex items-center gap-2">
            <Logo id={id} name={name} size={20} />
            <CardTitle className="min-w-0 flex-1 truncate">
              {inside ? (
                <button
                  type="button"
                  className="after:absolute after:inset-0 after:rounded-[inherit] focus-visible:underline"
                  onClick={() => setOpen(id)}
                >
                  {name}
                </button>
              ) : (
                name
              )}
            </CardTitle>
            {inside && (
              <ChevronRight
                size={14}
                aria-hidden
                className="shrink-0 text-muted-foreground"
              />
            )}
          </div>
        </CardHeader>
        <CardContent className="flex-1 text-xs text-muted-foreground">
          {mcp.errors[id] ? (
            <span role="alert" className="text-error">
              {mcp.errors[id]}
            </span>
          ) : (
            about(id)
          )}
        </CardContent>
        <CardFooter className="flex-wrap gap-2">
          <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
            {where === "going" ? (
              <Spinner aria-hidden size="sm" />
            ) : (
              <StatusIndicator status={TONE[where]} />
            )}
            {state(where)}
          </span>
          {where === "off" && (
            <Button
              size="sm"
              variant="secondary"
              disabled={mcp.phase !== "ok"}
              aria-label={t("work.settings.connectors.connectTo", { name })}
              onClick={() => void mcp.connect(s)}
            >
              {mcp.errors[id]
                ? t("providers.connectors.retry")
                : t("work.settings.cloud.connect")}
            </Button>
          )}
          {attempt && (
            <>
              <Button size="sm" variant="secondary" asChild>
                <a href={attempt.url} target="_blank" rel="noopener noreferrer">
                  {t("providers.connectors.openPage")}
                </a>
              </Button>
              <Button
                size="sm"
                variant="ghost"
                onClick={() => {
                  setAddress("");
                  setPasting(s);
                }}
              >
                {t("providers.connectors.paste")}
              </Button>
              <Button size="sm" variant="ghost" onClick={() => mcp.cancel(s)}>
                {t("work.cancel")}
              </Button>
            </>
          )}
        </CardFooter>
      </Card>
    );
  };
  const grid = (list: typeof all) => (
    <div className="grid gap-3 @min-[28rem]/connectors:grid-cols-2 @min-[42rem]/connectors:grid-cols-3">
      {list.map(card)}
    </div>
  );
  return (
    <section
      id="settings-connectors"
      className="@container/connectors flex flex-col gap-4"
    >
      <PageTitle
        title={t("work.settings.connectors.title")}
        description={t("work.settings.connectors.description")}
      />
      {mcp.phase !== "ok" && (
        <Unread
          kind={mcp.phase}
          loading={t("mcp.loading")}
          title={
            mcp.phase === "loading"
              ? undefined
              : t(`providers.connectors.${mcp.phase}`)
          }
          baseUrl={connection.baseUrl}
          onRetry={mcp.refresh}
        />
      )}
      {mine.length > 0 && (
        <>
          <h3 className="m-0 text-ui font-semibold">
            {t("providers.connectors.mine")}
          </h3>
          {grid(mine)}
          {rest.length > 0 && (
            <h3 className="m-0 text-ui font-semibold">
              {t("providers.connectors.rest")}
            </h3>
          )}
        </>
      )}
      {grid(rest)}
      <p className="m-0 text-xs text-muted-foreground">
        {t("providers.connectors.other")}{" "}
        <Button variant="link" size="xs" asChild>
          <a href="#/settings/mcp">{t("providers.connectors.otherGo")}</a>
        </Button>
      </p>
      {pasting && (
        <FormDialog
          title={t("providers.connectors.paste")}
          saveLabel={t("providers.connectors.finish")}
          ready={!!address.trim()}
          onClose={() => setPasting(null)}
          onSave={() => {
            void mcp.finish(pasting, address.trim());
            setPasting(null);
          }}
        >
          <Field
            label={t("providers.connectors.address")}
            hint={t("providers.connectors.addressHint")}
          >
            <Input
              autoFocus
              value={address}
              spellCheck={false}
              autoComplete="off"
              onChange={(e) => setAddress(e.target.value)}
            />
          </Field>
        </FormDialog>
      )}
    </section>
  );
}

/** A signed-in service: leave it, pause it, and switch its tools one by one. */
function Detail({
  service,
  server,
  at: where,
  error,
  back,
  mcp,
}: {
  service: Service;
  server: McpServer;
  at: At;
  error?: string;
  back: () => void;
  mcp: ReturnType<typeof useConnectors>;
}) {
  const [id, name] = service;
  const names = server.toolNames.map((x) => x.name);
  const offered = server.allowedTools ?? names;
  const toggle = (tool: string, on: boolean) => {
    const next = on ? [...offered, tool] : offered.filter((x) => x !== tool);
    void mcp.change(service, {
      allowed_tools: names.every((n) => next.includes(n)) ? null : next,
    });
  };
  const leave = async () => {
    const sure = await confirm({
      variant: "danger",
      title: t("providers.removeTitle", { name }),
      message: t("providers.connectors.leaveHelp", { name }),
      confirmText: t("providers.connectors.disconnect"),
      cancelText: t("work.cancel"),
    });
    if (!sure) return;
    back();
    await mcp.disconnect(service);
  };
  return (
    <div id="settings-connectors" className="flex flex-col gap-5">
      <div>
        <Button variant="ghost" size="sm" className="-ml-3" onClick={back}>
          <ArrowLeft size={14} />
          {t("work.settings.connectors.title")}
        </Button>
      </div>
      <div className="flex flex-wrap items-center gap-3">
        <Logo id={id} name={name} size={40} />
        <div className="min-w-0 flex-1 basis-48">
          <h3 className="m-0 truncate text-base font-semibold">{name}</h3>
          <p className="m-0 text-xs text-muted-foreground">{about(id)}</p>
        </div>
        <Button variant="secondary" size="sm" onClick={() => void leave()}>
          {t("providers.connectors.disconnect")}
        </Button>
        <Switch
          label={t("providers.connectors.use", { name })}
          checked={server.enabled}
          disabled={!server.editable}
          onCheckedChange={(enabled) => void mcp.change(service, { enabled })}
        />
      </div>
      {error && <Alert variant="error">{error}</Alert>}
      {where === "bad" && (
        <Alert
          variant="warning"
          actions={
            <Button size="sm" onClick={() => void mcp.reconnect(service)}>
              {t("providers.connectors.retry")}
            </Button>
          }
        >
          {state("bad")}
        </Alert>
      )}
      {where === "paused" && (
        <Alert variant="neutral">
          {t("providers.connectors.paused", { name })}
        </Alert>
      )}
      {(
        [
          ["reads", server.toolNames.filter((x) => x.readOnly)],
          ["writes", server.toolNames.filter((x) => !x.readOnly)],
        ] as const
      ).map(
        ([kind, tools]) =>
          tools.length > 0 && (
            <SettingsGroup
              key={kind}
              // i18n-keys: providers.connectors.kind.
              title={tr(`providers.connectors.kind.${kind}`)}
            >
              {tools.map((x) => (
                <SettingRow
                  key={x.name}
                  title={<span className="font-mono text-xs">{x.name}</span>}
                  control={
                    <Switch
                      label={x.name}
                      checked={offered.includes(x.name)}
                      disabled={!server.editable}
                      onCheckedChange={(on) => toggle(x.name, on)}
                    />
                  }
                />
              ))}
            </SettingsGroup>
          ),
      )}
    </div>
  );
}
