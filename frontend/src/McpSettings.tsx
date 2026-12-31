import { RecordList, RecordRow } from "@yuhuanowo/yunui/patterns";
import { useCallback, useEffect, useState } from "react";
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  CopyField,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogTitle,
  EmptyState,
  Field,
  Input,
  ScrollFade,
  Spinner,
  StatusIndicator,
  Switch,
  confirm,
} from "@yuhuanowo/yunui";
import { SettingRow, SettingsGroup } from "@yuhuanowo/yunui/patterns";
import {
  LogIn,
  LogOut,
  Pencil,
  Plus,
  RefreshCw,
  Server,
  Shapes,
  Wrench,
} from "lucide-react";
import { PageTitle, RowMenu } from "./settings/shared";
import { Unread } from "./settings/unread";
import type { Connection } from "./api";
import ServerIcon from "./ServerIcon";
import ServerIconDialog from "./ServerIconDialog";
import { AdminError } from "./admin-settings-api";
import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { copyLabels } from "./copy-labels.ts";
import { t, tr, useLocale } from "./i18n/index.ts";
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
  signOutServer,
  type McpServer,
  type McpSignInAttempt,
} from "./mcp-api";

type Phase = "loading" | "ok" | "denied" | "unsupported" | "error";

const stateTone = (s: McpServer["state"]) =>
  s === "connected"
    ? "online"
    : s === "connecting" || s === "auth_required"
      ? "away"
      : s === "disabled"
        ? "neutral"
        : "busy";

const failure = (e: unknown): string =>
  e instanceof AdminError
    ? e.status === 409
      ? t("mcp.error.conflict")
      : e.status === 403
        ? t("mcp.error.refused")
        : e.message
    : t("settings.admin.error.network");

/** Settings > MCP servers: the tool servers the engine connects to, their sign-ins and what their tools may do. */
export default function McpSettings({
  connection,
}: {
  connection: Connection;
}) {
  useLocale();
  const epoch = useAdminKeyEpoch();
  const [servers, setServers] = useState<McpServer[]>([]),
    [phase, setPhase] = useState<Phase>("loading"),
    [tick, setTick] = useState(0),
    [notice, setNotice] = useState(""),
    [busy, setBusy] = useState(""),
    [editing, setEditing] = useState<McpServer | "new" | null>(null),
    [toolsOf, setToolsOf] = useState<McpServer | null>(null),
    [iconOf, setIconOf] = useState<McpServer | null>(null),
    [signingIn, setSigningIn] = useState<string | null>(null);
  const refresh = useCallback(() => setTick((n) => n + 1), []);

  useEffect(() => {
    const controller = new AbortController();
    listServers(connection, controller.signal)
      .then((list) => {
        if (controller.signal.aborted) return;
        setServers(list);
        setPhase("ok");
      })
      .catch((e: unknown) => {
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
      });
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, tick, epoch]);

  // a server that is still connecting is asked about again
  const connecting = servers.some((s) => s.state === "connecting");
  useEffect(() => {
    if (!connecting) return;
    const timer = setTimeout(refresh, 2000);
    return () => clearTimeout(timer);
  }, [connecting, servers, refresh]);

  async function act(name: string, run: () => Promise<void>) {
    setNotice("");
    setBusy(name);
    try {
      await run();
    } catch (e) {
      setNotice(failure(e));
    } finally {
      setBusy("");
      refresh();
    }
  }
  async function askRemove(s: McpServer) {
    const sure = await confirm({
      variant: "danger",
      title: t("mcp.remove.title"),
      message: t("mcp.remove.body", { name: s.name }),
      confirmText: t("mcp.remove.confirm"),
      cancelText: t("settings.admin.cancel"),
    });
    if (sure) await act(s.name, () => removeServer(connection, s.name));
  }

  const add = (
    <Button size="sm" onClick={() => setEditing("new")} data-testid="mcp-add">
      <Plus size={14} />
      {t("mcp.add")}
    </Button>
  );

  return (
    <div className="flex flex-col gap-6" data-testid="mcp-servers">
      <PageTitle
        title={t("mcp.title")}
        description={t("mcp.description")}
        action={phase === "ok" ? add : undefined}
      />
      {notice && (
        <Alert
          variant="error"
          onDismiss={() => setNotice("")}
          dismissLabel={t("settings.admin.dismiss")}
        >
          {notice}
        </Alert>
      )}
      {phase !== "ok" && (
        <Unread
          kind={phase}
          loading={t("mcp.loading")}
          title={
            phase === "denied"
              ? t("mcp.denied")
              : phase === "unsupported"
                ? t("mcp.unsupported")
                : t("mcp.error.load")
          }
          baseUrl={connection.baseUrl}
          onRetry={refresh}
        />
      )}
      {phase === "ok" && (
        <SettingsGroup>
          <RecordList className="-mx-3 my-1">
            {servers.map((s) => (
              <ServerRow
                key={s.name}
                s={s}
                busy={busy === s.name}
                onToggle={(on) =>
                  void act(s.name, () =>
                    patchServer(connection, s.name, { enabled: on }),
                  )
                }
                onReconnect={() =>
                  void act(s.name, () => reconnectServer(connection, s.name))
                }
                onSignIn={() => setSigningIn(s.name)}
                onSignOut={() =>
                  void act(s.name, () => signOutServer(connection, s.name))
                }
                onEdit={() => setEditing(s)}
                onTools={() => setToolsOf(s)}
                onIcon={() => setIconOf(s)}
                onRemove={() => void askRemove(s)}
              />
            ))}
          </RecordList>
          {servers.length === 0 && (
            <EmptyState
              icon={<Server />}
              title={t("mcp.empty.title")}
              description={t("mcp.empty.description")}
            />
          )}
        </SettingsGroup>
      )}
      {editing && (
        <ServerForm
          target={editing}
          connection={connection}
          onClose={() => setEditing(null)}
          onSaved={() => {
            setEditing(null);
            refresh();
          }}
        />
      )}
      {toolsOf && (
        <ToolsDialog
          server={toolsOf}
          connection={connection}
          onClose={() => setToolsOf(null)}
          onSaved={() => {
            setToolsOf(null);
            refresh();
          }}
        />
      )}
      {iconOf && (
        <ServerIconDialog server={iconOf} onClose={() => setIconOf(null)} />
      )}
      {signingIn && (
        <SignInDialog
          name={signingIn}
          connection={connection}
          onClose={() => {
            setSigningIn(null);
            refresh();
          }}
        />
      )}
    </div>
  );
}

function ServerRow({
  s,
  busy,
  onToggle,
  onReconnect,
  onSignIn,
  onSignOut,
  onEdit,
  onTools,
  onIcon,
  onRemove,
}: {
  s: McpServer;
  busy: boolean;
  onToggle: (on: boolean) => void;
  onReconnect: () => void;
  onSignIn: () => void;
  onSignOut: () => void;
  onEdit: () => void;
  onTools: () => void;
  onIcon: () => void;
  onRemove: () => void;
}) {
  const remote = s.transport !== "stdio";
  const signedIn = s.signIn === "signed_in" || s.signIn === "renewable";
  const needsSignIn =
    remote &&
    s.enabled &&
    (s.state === "auth_required" || s.signIn === "expired");
  return (
    <RecordRow
      data-testid={`mcp-server-${s.name}`}
      data-state={s.state}
      icon={<ServerIcon server={s} size={28} />}
      title={s.name}
      badges={
        <StatusIndicator status={stateTone(s.state)}>
          {/* i18n-keys: mcp.state. */}
          {tr(`mcp.state.${s.state}`)}
        </StatusIndicator>
      }
      description={
        <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <span>{t("mcp.toolCount", { count: s.tools })}</span>
          {s.autoApprove.length > 0 && (
            <span>{t("mcp.autoCount", { count: s.autoApprove.length })}</span>
          )}
          {remote && s.signIn !== "none" && (
            <Badge>
              {/* i18n-keys: mcp.signIn. */}
              {tr(`mcp.signIn.${s.signIn}`)}
            </Badge>
          )}
        </span>
      }
      actions={
        <span className="flex items-center gap-2">
          <Switch
            label={t("mcp.enable", { name: s.name })}
            checked={s.enabled}
            disabled={busy || !s.editable}
            onCheckedChange={onToggle}
          />
          <RowMenu
            name={s.name}
            removeDisabled={!s.editable}
            onRemove={onRemove}
            items={[
              {
                label: t("mcp.tools.open"),
                icon: <Wrench size={14} />,
                onSelect: onTools,
              },
              {
                label: t("mcp.icon"),
                icon: <Shapes size={14} />,
                onSelect: onIcon,
              },
              {
                label: t("mcp.reconnect"),
                icon: <RefreshCw size={14} />,
                disabled: !s.enabled || !s.editable,
                onSelect: onReconnect,
              },
              ...(remote && s.enabled && s.signIn !== "fixed"
                ? [
                    {
                      label: signedIn
                        ? t("mcp.signInAgain")
                        : t("mcp.signInButton"),
                      icon: <LogIn size={14} />,
                      onSelect: onSignIn,
                    },
                  ]
                : []),
              ...(remote && signedIn
                ? [
                    {
                      label: t("mcp.signOut"),
                      icon: <LogOut size={14} />,
                      disabled: busy,
                      onSelect: onSignOut,
                    },
                  ]
                : []),
              {
                label: t("mcp.edit"),
                icon: <Pencil size={14} />,
                disabled: !s.editable || !remote,
                onSelect: onEdit,
              },
            ]}
          />
        </span>
      }
    >
      <div className="px-3 pb-2 ps-[2.375rem] text-2xs text-muted-foreground">
        <span className="block break-all">
          {remote ? s.url : t("mcp.local")}
        </span>
        {!s.editable && <span className="block">{t("mcp.stdioReadOnly")}</span>}
        {needsSignIn && (
          <Button size="sm" className="mt-1" onClick={onSignIn}>
            {t("mcp.signInButton")}
          </Button>
        )}
      </div>
    </RecordRow>
  );
}

function ServerForm({
  target,
  connection,
  onClose,
  onSaved,
}: {
  target: McpServer | "new";
  connection: Connection;
  onClose: () => void;
  onSaved: () => void;
}) {
  const old = target === "new" ? null : target;
  const [name, setName] = useState(old?.name ?? ""),
    [url, setUrl] = useState(old?.url ?? ""),
    [rights, setRights] = useState(""),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  async function submit() {
    if (!name.trim()) return setError(t("mcp.form.nameRequired"));
    if (!isWebAddress(url.trim())) return setError(t("mcp.form.urlRequired"));
    setBusy(true);
    setError("");
    try {
      if (!old)
        await addServer(
          connection,
          name.trim(),
          url.trim(),
          rights.split(/[\s,]+/).filter(Boolean),
        );
      else if (url.trim() !== old.url)
        await patchServer(connection, old.name, { url: url.trim() });
      onSaved();
    } catch (e) {
      // changing an address is refused when a saved key would go to another service with it
      setError(
        old && e instanceof AdminError && e.status === 409
          ? t("mcp.form.keyStays")
          : failure(e),
      );
    } finally {
      setBusy(false);
    }
  }
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        data-testid="mcp-form"
        closeLabel={t("settings.admin.dismiss")}
      >
        <DialogTitle>
          {old ? t("mcp.form.editTitle", { name: old.name }) : t("mcp.add")}
        </DialogTitle>
        <DialogDescription>{t("mcp.form.help")}</DialogDescription>
        <form
          className="space-y-3"
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          {!old && (
            <Field label={t("mcp.form.name")}>
              <Input
                value={name}
                onChange={(e) => setName(e.target.value)}
                autoFocus
              />
            </Field>
          )}
          <Field label={t("mcp.form.url")} error={error || undefined}>
            <Input
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://mcp.example.com/mcp"
              inputMode="url"
              spellCheck={false}
            />
          </Field>
          {!old && (
            <Field label={t("mcp.form.rights")} hint={t("mcp.form.rightsHint")}>
              <Input
                value={rights}
                onChange={(e) => setRights(e.target.value)}
                spellCheck={false}
              />
            </Field>
          )}
          <DialogFooter>
            <Button type="button" variant="ghost" size="sm" onClick={onClose}>
              {t("settings.admin.cancel")}
            </Button>
            <Button type="submit" size="sm" disabled={busy}>
              {t("mcp.form.save")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function ToolsDialog({
  server,
  connection,
  onClose,
  onSaved,
}: {
  server: McpServer;
  connection: Connection;
  onClose: () => void;
  onSaved: () => void;
}) {
  // the server's tools, plus any the configuration names that the server does not list
  const names = [
    ...new Set([
      ...server.toolNames.map((x) => x.name),
      ...(server.allowedTools ?? []),
      ...server.autoApprove,
    ]),
  ];
  const [all, setAll] = useState(server.allowedTools === null),
    [offered, setOffered] = useState<string[]>(server.allowedTools ?? names),
    [auto, setAuto] = useState<string[]>(server.autoApprove),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const set = (list: string[], name: string, on: boolean) =>
    on ? [...new Set([...list, name])] : list.filter((x) => x !== name);
  async function save() {
    setBusy(true);
    setError("");
    try {
      await patchServer(connection, server.name, {
        allowed_tools: all ? null : names.filter((n) => offered.includes(n)),
        auto_approve: names.filter((n) => auto.includes(n)),
      });
      onSaved();
    } catch (e) {
      setError(failure(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        data-testid="mcp-tools"
        closeLabel={t("settings.admin.dismiss")}
      >
        <DialogTitle>{t("mcp.tools.title", { name: server.name })}</DialogTitle>
        <DialogDescription>{t("mcp.tools.cost")}</DialogDescription>
        {names.length === 0 ? (
          <p className="text-sm text-muted-foreground">{t("mcp.tools.none")}</p>
        ) : (
          <>
            <SettingRow
              stack={false}
              title={t("mcp.tools.offerAll")}
              control={
                <Switch
                  label={t("mcp.tools.offerAll")}
                  checked={all}
                  disabled={!server.editable}
                  onCheckedChange={setAll}
                />
              }
            />
            <ScrollFade className="max-h-[45dvh]" data-testid="mcp-tool-list">
              <ul>
                {names.map((n) => (
                  <li key={n}>
                    <SettingRow
                      title={
                        <span className="break-all font-mono text-xs">
                          {n}
                          {server.toolNames.find((x) => x.name === n)
                            ?.readOnly && (
                            <Badge className="ml-2">
                              {t("mcp.tools.readOnly")}
                            </Badge>
                          )}
                        </span>
                      }
                      control={
                        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                          <label className="flex items-center gap-1.5 text-xs">
                            <Checkbox
                              aria-label={t("mcp.tools.offerOne", { name: n })}
                              checked={all || offered.includes(n)}
                              disabled={all || !server.editable}
                              onCheckedChange={(v) =>
                                setOffered((x) => set(x, n, v === true))
                              }
                            />
                            {t("mcp.tools.offer")}
                          </label>
                          <label className="flex items-center gap-1.5 text-xs">
                            <Checkbox
                              aria-label={t("mcp.tools.autoOne", { name: n })}
                              checked={auto.includes(n)}
                              disabled={!server.editable}
                              onCheckedChange={(v) =>
                                setAuto((x) => set(x, n, v === true))
                              }
                            />
                            {t("mcp.tools.auto")}
                          </label>
                        </div>
                      }
                    />
                  </li>
                ))}
              </ul>
            </ScrollFade>
          </>
        )}
        {error && <Alert variant="error">{error}</Alert>}
        <DialogFooter>
          <Button variant="ghost" size="sm" onClick={onClose}>
            {t("settings.admin.cancel")}
          </Button>
          <Button
            size="sm"
            disabled={busy || !server.editable || names.length === 0}
            onClick={() => void save()}
          >
            {t("mcp.form.save")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

/** Open the server's page (here or on another device), then give the console the address the browser ended on. */
function SignInDialog({
  name,
  connection,
  onClose,
}: {
  name: string;
  connection: Connection;
  onClose: () => void;
}) {
  const [attempt, setAttempt] = useState<McpSignInAttempt | null>(null),
    [state, setState] = useState<"starting" | "waiting" | "completed" | "gone">(
      "starting",
    ),
    [address, setAddress] = useState(""),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");

  async function start() {
    setState("starting");
    setError("");
    try {
      const made = await beginSignIn(connection, name);
      if (!isWebAddress(made.url)) throw new AdminError(0, "", "invalid");
      setAttempt(made);
      setState("waiting");
    } catch (e) {
      setError(failure(e));
      setState("gone");
    }
  }
  useEffect(() => {
    void start();
  }, []);
  // the sign-in may be finished elsewhere (the command line, this Mac's own browser)
  useEffect(() => {
    if (state !== "waiting" || !attempt) return;
    const controller = new AbortController();
    const timer = setInterval(() => {
      signInState(connection, name, attempt.id, controller.signal)
        .then((s) => {
          if (s === "completed") setState("completed");
          else if (s !== "waiting") setState("gone");
        })
        .catch(() => undefined);
    }, 3000);
    return () => {
      clearInterval(timer);
      controller.abort();
    };
  }, [state, attempt]);

  async function finish() {
    if (!attempt) return;
    setBusy(true);
    setError("");
    try {
      await finishSignIn(connection, name, attempt.id, address.trim());
      setState("completed");
    } catch (e) {
      setError(
        e instanceof AdminError && e.status === 400
          ? t("mcp.login.wrongAddress")
          : failure(e),
      );
    } finally {
      setBusy(false);
    }
  }
  function close() {
    if (attempt && state === "waiting")
      void cancelSignIn(connection, name, attempt.id).catch(() => undefined);
    onClose();
  }
  return (
    <Dialog open onOpenChange={(open) => !open && close()}>
      <DialogContent
        data-testid="mcp-login"
        closeLabel={t("settings.admin.dismiss")}
      >
        <DialogTitle>{t("mcp.login.title", { name })}</DialogTitle>
        <DialogDescription>{t("mcp.login.help")}</DialogDescription>
        {state === "starting" && <Spinner label={t("mcp.login.starting")} />}
        {state === "waiting" && attempt && (
          <form
            className="space-y-4"
            onSubmit={(e) => {
              e.preventDefault();
              void finish();
            }}
          >
            <Button asChild>
              <a href={attempt.url} target="_blank" rel="noopener noreferrer">
                {t("mcp.login.open")}
              </a>
            </Button>
            <Field label={t("mcp.login.other")}>
              <CopyField
                value={attempt.url}
                labels={copyLabels(t("mcp.login.other"))}
              />
            </Field>
            <Field
              label={t("mcp.login.address")}
              hint={t("mcp.login.addressHint")}
              error={error || undefined}
            >
              <Input
                value={address}
                onChange={(e) => setAddress(e.target.value)}
                spellCheck={false}
                autoComplete="off"
              />
            </Field>
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <Spinner size="sm" />
              <span role="status">{t("mcp.login.waiting")}</span>
            </div>
            <DialogFooter>
              <Button type="button" variant="ghost" size="sm" onClick={close}>
                {t("mcp.login.cancel")}
              </Button>
              <Button
                type="submit"
                size="sm"
                disabled={busy || !address.trim()}
              >
                {t("mcp.login.finish")}
              </Button>
            </DialogFooter>
          </form>
        )}
        {(state === "completed" || state === "gone") && (
          <>
            <p className="text-sm" role="status">
              {state === "completed"
                ? t("mcp.login.done")
                : error || t("mcp.login.expired")}
            </p>
            <DialogFooter>
              {state === "gone" && (
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => void start()}
                >
                  {t("mcp.login.again")}
                </Button>
              )}
              <Button size="sm" onClick={onClose}>
                {t("mcp.login.close")}
              </Button>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
