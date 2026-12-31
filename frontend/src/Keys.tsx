import { detailText } from "./errors.ts";
import { StateMessage } from "@yuhuanowo/yunui";
import { detailsLabels } from "./copy-labels.ts";
import { RecordList, RecordRow } from "@yuhuanowo/yunui/patterns";
import { DocLink } from "./docs/DocLink";
import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { copyLabels } from "./copy-labels.ts";
import { useRouteAction } from "./useRouteAction";
import { PageTitle } from "./settings/shared";
import { useCallback, useEffect, useMemo, useState, useContext } from "react";
import {
  Alert,
  SegmentedSelect,
  Badge,
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
  Checkbox,
  confirm,
  EmptyState,
  Input,
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  NumberInput,
  Progress,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  StatusIndicator,
  Switch,
  Tag,
  IconButton,
  IconTile,
  Field,
  CopyField,
  DatePicker,
} from "@yuhuanowo/yunui";
import {
  DashboardPage,
  DataTable,
  type DataTableColumn,
  GroupLabel,
  SettingsGroup,
} from "@yuhuanowo/yunui/patterns";
import {
  KeyRound,
  MoreHorizontal,
  Pencil,
  Plus,
  RotateCw,
  Trash2,
} from "lucide-react";
import { ModelEntity } from "@yuhuanowo/yunui/model";
import { Columns } from "./AnalyticsPanels";
import type { Connection } from "./api";
import { AdminError } from "./admin-settings-api";
import {
  KEY_CLASSES,
  QUOTA_FIELDS,
  SCOPES,
  createKey,
  dailySeries,
  deleteKey,
  epochToLocal,
  getUsage,
  getKeyList,
  localToEpoch,
  patchKey,
  quotaFill,
  rotateKey,
  type ApiKey,
  type CreatedKey,
  type KeyClass,
  type KeyDraft,
  type Quotas,
  type KeyStoreProblem,
  type Scope,
  type UsageDay,
} from "./admin-keys-api";
import { keepMadeKey } from "./admin-key.ts";
import { Unread } from "./settings/unread";
import { t, useLocale } from "./i18n/index.ts";
import {
  dateOnly,
  dateTime,
  number,
  relative,
  useMinWidth,
  InSettings,
} from "./ui";

type Phase = "loading" | "ok" | "unsupported" | "denied" | "error";

const emptyQuotas = (): Quotas => ({
  requests_per_day: null,
  tokens_per_day: null,
  max_concurrent: null,
});

/** Multiple API keys: create (secret shown once), rotate, disable, delete, edit quotas, per-key usage. */
export default function Keys({
  connection,
  useHere,
}: {
  connection: Connection;
  /** Send this key from the console from now on (this session). */
  useHere?: (token: string) => void;
}) {
  const keyEpoch = useAdminKeyEpoch();
  useLocale();
  const wide = useMinWidth(768);
  const [keys, setKeys] = useState<ApiKey[]>([]),
    [problem, setProblem] = useState<KeyStoreProblem | null>(null),
    [usage, setUsage] = useState<UsageDay[]>([]),
    [usageError, setUsageError] = useState<unknown>(null),
    [phase, setPhase] = useState<Phase>("loading"),
    [editing, setEditing] = useState<ApiKey | "new" | null>(null),
    [created, setCreated] = useState<{
      what: "create" | "rotate";
      made: CreatedKey;
    } | null>(null),
    [notice, setNotice] = useState(""),
    [tick, setTick] = useState(0);
  const refresh = useCallback(() => setTick((n) => n + 1), []);
  // Palette verb `#/keys?action=create`: open the create form once the list has loaded.
  const [wantCreate, setWantCreate] = useState(false);
  useRouteAction("keys", (action) => {
    if (action === "create") setWantCreate(true);
  });
  useEffect(() => {
    if (wantCreate && phase === "ok") {
      setWantCreate(false);
      setEditing("new");
    }
  }, [wantCreate, phase]);

  useEffect(() => {
    const controller = new AbortController();
    void Promise.all([
      getKeyList(connection, controller.signal),
      getUsage(connection, 30, controller.signal).then(
        (rows) => ({ rows, error: null as unknown }),
        (error: unknown) => ({ rows: [] as UsageDay[], error }),
      ),
    ])
      .then(([k, u]) => {
        if (controller.signal.aborted) return;
        setKeys(k.keys);
        setProblem(k.problem);
        setUsage(u.rows);
        setUsageError(u.error);
        setPhase("ok");
      })
      .catch((e) => {
        if (controller.signal.aborted) return;
        setPhase(
          e instanceof AdminError
            ? e.unsupported
              ? "unsupported"
              : e.denied
                ? "denied"
                : "error"
            : "error",
        );
      });
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, tick, keyEpoch]);

  async function askRotate(k: ApiKey) {
    const sure = await confirm({
      variant: "warning",
      title: t("keys.rotate.title"),
      message: t("keys.rotate.body", { name: k.name }),
      confirmText: t("keys.rotate.confirm"),
      cancelText: t("settings.admin.cancel"),
    });
    if (sure)
      await act(async () => {
        const made = await rotateKey(connection, k.id);
        keepMadeKey(connection.baseUrl, made);
        setCreated({ what: "rotate", made });
      });
  }
  async function askDelete(k: ApiKey) {
    const sure = await confirm({
      variant: "danger",
      title: t("keys.delete.title"),
      message: t("keys.delete.body", { name: k.name }),
      confirmText: t("keys.delete.confirm"),
      cancelText: t("settings.admin.cancel"),
    });
    if (sure) await act(() => deleteKey(connection, k.id));
  }
  async function act(run: () => Promise<void>) {
    setNotice("");
    try {
      await run();
      refresh();
    } catch (e) {
      setNotice(
        e instanceof AdminError ? e.message : t("settings.admin.error.network"),
      );
    }
  }

  return (
    <DashboardPage data-testid="keys">
      <PageTitle
        title={t("keys.title")}
        description={t("keys.description")}
        action={
          phase === "ok" ? (
            <Button size="sm" onClick={() => setEditing("new")}>
              <Plus size={14} />
              {t("keys.create")}
            </Button>
          ) : undefined
        }
      />
      <DocLink slug="api/overview" label={t("docs.link.keys")} />
      {phase !== "ok" && (
        <Unread
          kind={phase}
          loading={t("keys.loading")}
          title={
            phase === "loading"
              ? undefined
              : t(`keys.unavailable.${phase}.title`)
          }
          description={
            phase === "loading"
              ? undefined
              : t(`keys.unavailable.${phase}.description`)
          }
          baseUrl={connection.baseUrl}
          onRetry={refresh}
        />
      )}
      {created && (
        <SecretCard
          what={created.what}
          made={created.made}
          // making the first key switches auth on, and a browser with none is refused inference (B-039). Only an
          // admin key is offered: a lesser one would be sent everywhere and close the console's own pages
          useHere={
            !connection.token && created.made.key.scopes.includes("admin")
              ? useHere
              : undefined
          }
          onDone={() => setCreated(null)}
        />
      )}
      {notice && <Alert variant="error">{notice}</Alert>}
      {phase === "ok" && problem && (
        <div data-testid="keys-problem">
          <Alert variant="warning" title={t(`keys.problem.${problem.reason}`)}>
            {t("keys.problem.recover", { path: problem.path })}
          </Alert>
        </div>
      )}
      {phase === "ok" && (
        <>
          <div className="min-w-0" data-testid="keys-list">
            <GroupLabel
              title={t("keys.list.title")}
              description={t("keys.list.description", { count: keys.length })}
            />
            {keys.length === 0 ? (
              <SettingsGroup>
                <EmptyState
                  icon={<KeyRound />}
                  title={t("keys.empty.title")}
                  description={t("keys.empty.description")}
                />
              </SettingsGroup>
            ) : !wide ? (
              // a phone keeps its own cards: the name and switch, the two quotas side by side, the actions in words
              <SettingsGroup>
                <RecordList className="-mx-3 my-1" data-testid="keys-cards">
                  {keys.map((k) => (
                    <KeyCard
                      key={k.id}
                      k={k}
                      onToggle={(on) =>
                        void act(
                          async () =>
                            void (await patchKey(connection, k.id, {
                              enabled: on,
                            })),
                        )
                      }
                      onEdit={() => setEditing(k)}
                      onRotate={() => void askRotate(k)}
                      onDelete={() => void askDelete(k)}
                    />
                  ))}
                </RecordList>
              </SettingsGroup>
            ) : (
              <KeyTable
                keys={keys}
                onToggle={(k, on) =>
                  void act(
                    async () =>
                      void (await patchKey(connection, k.id, {
                        enabled: on,
                      })),
                  )
                }
                onEdit={(k) => setEditing(k)}
                onRotate={(k) => void askRotate(k)}
                onDelete={(k) => void askDelete(k)}
              />
            )}
          </div>
          <UsageChart keys={keys} usage={usage} error={usageError} />
        </>
      )}
      <KeyForm
        key={editing === "new" ? "new" : (editing?.id ?? "closed")}
        target={editing}
        onClose={() => setEditing(null)}
        onSubmit={async (draft) => {
          if (editing === "new") {
            const made = await createKey(connection, draft);
            keepMadeKey(connection.baseUrl, made);
            setCreated({ what: "create", made });
          } else if (editing) {
            await patchKey(connection, editing.id, draft);
          }
          setEditing(null);
          refresh();
        }}
      />
    </DashboardPage>
  );
}

function SecretCard({
  what,
  made,
  onDone,
  useHere,
}: {
  what: "create" | "rotate";
  made: CreatedKey;
  onDone: () => void;
  useHere?: (token: string) => void;
}) {
  return (
    <div className="space-y-3" data-testid="key-secret">
      <Alert variant="warning">
        {what === "create"
          ? t("keys.secret.titleCreate", { name: made.key.name })
          : t("keys.secret.titleRotate", { name: made.key.name })}
      </Alert>
      <Field label={t("keys.secret.label")}>
        {/* YunUI's one-time secret: dots until shown; where copying fails it shows the whole key to select by hand */}
        <CopyField
          secret
          showOnce
          value={made.secret}
          labels={{
            ...copyLabels(),
            show: t("keys.secret.show"),
            hide: t("keys.secret.hide"),
            warning: t("keys.secret.warning"),
          }}
        />
      </Field>
      <p className="text-xs text-muted-foreground">
        {t("keys.secret.use", { env: "YUNSHU_AUTH_TOKEN" })}
      </p>
      <div className="flex flex-wrap gap-2">
        {useHere && (
          <Button size="sm" onClick={() => useHere(made.secret)}>
            {t("keys.secret.useHere")}
          </Button>
        )}
        <Button size="sm" variant="secondary" onClick={onDone}>
          {t("keys.secret.done")}
        </Button>
      </div>
    </div>
  );
}

function QuotaCell({
  used,
  quota,
  label,
}: {
  used: number;
  quota: number | null;
  label: string;
}) {
  const fill = quotaFill(used, quota);
  return (
    <div className="min-w-32">
      <div className="flex items-baseline gap-1 text-sm tabular-nums">
        <span>{number(used, 0)}</span>
        <span className="text-xs text-muted-foreground">
          {quota ? `/ ${number(quota, 0)}` : t("keys.unlimited")}
        </span>
      </div>
      {fill != null && (
        <Progress
          className="mt-1"
          value={Math.min(100, fill * 100)}
          label={label}
        />
      )}
    </div>
  );
}

function KeyCard({
  k,
  onToggle,
  onEdit,
  onRotate,
  onDelete,
}: {
  k: ApiKey;
  onToggle: (on: boolean) => void;
  onEdit: () => void;
  onRotate: () => void;
  onDelete: () => void;
}) {
  return (
    <RecordRow
      data-key-id={k.id}
      title={k.name}
      description={<span className="font-mono">{k.prefix}…</span>}
      actions={
        <Switch
          label={t("keys.toggleAria", { name: k.name })}
          checked={k.enabled}
          onCheckedChange={onToggle}
        />
      }
    >
      <div className="space-y-3 px-3 pb-3">
        <span className="flex flex-wrap gap-1">
          {k.scopes.map((s) => (
            <Tag key={s} className="whitespace-nowrap">
              {t(`keys.scope.${s}`)}
            </Tag>
          ))}
          {k.requestClass === "background" && (
            <Tag className="whitespace-nowrap">
              {t("keys.class.background")}
            </Tag>
          )}
          {k.quotas.max_concurrent != null && (
            <Tag className="whitespace-nowrap">
              {t("keys.table.concurrent", { n: k.quotas.max_concurrent })}
            </Tag>
          )}
        </span>
        <div className="grid grid-cols-2 gap-4">
          <QuotaCell
            used={k.window.requests}
            quota={k.quotas.requests_per_day}
            label={t("keys.table.requests")}
          />
          <QuotaCell
            used={k.window.tokens}
            quota={k.quotas.tokens_per_day}
            label={t("keys.table.tokens")}
          />
        </div>
        <p className="text-xs text-muted-foreground">
          {t("keys.table.lastUsed")}{" "}
          {k.lastUsed == null
            ? "—"
            : relative(Math.max(0, Date.now() / 1000 - k.lastUsed))}
          {" · "}
          {t("keys.table.expires")}{" "}
          {k.expires == null
            ? t("keys.never")
            : k.expired
              ? t("keys.expired")
              : dateTime(k.expires * 1000)}
        </p>
        <span className="-ml-2 flex gap-1">
          <Button size="sm" variant="ghost" onClick={onEdit}>
            {t("keys.edit")}
          </Button>
          <Button size="sm" variant="ghost" onClick={onRotate}>
            {t("keys.rotate.button")}
          </Button>
          <Button size="sm" variant="ghost" onClick={onDelete}>
            {t("keys.delete.button")}
          </Button>
        </span>
      </div>
    </RecordRow>
  );
}

function QuotaFigure({
  used,
  quota,
  label,
}: {
  used: number;
  quota: number | null;
  label: string;
}) {
  const fill = quotaFill(used, quota);
  return (
    <div className="relative ml-auto w-fit min-w-20">
      <div>
        {number(used, 0)}{" "}
        <span className="text-xs text-muted-foreground">
          {quota ? `/ ${number(quota, 0)}` : t("keys.unlimited")}
        </span>
      </div>
      {fill != null && (
        <Progress
          className="absolute left-0 right-0 top-full mt-1"
          value={Math.min(100, fill * 100)}
          label={label}
        />
      )}
    </div>
  );
}

/** The keys in YunUI's DataTable: each figure column as wide as its widest value, cards on a phone. */
function KeyTable({
  keys,
  onToggle,
  onEdit,
  onRotate,
  onDelete,
}: {
  keys: ApiKey[];
  onToggle: (k: ApiKey, on: boolean) => void;
  onEdit: (k: ApiKey) => void;
  onRotate: (k: ApiKey) => void;
  onDelete: (k: ApiKey) => void;
}) {
  // one line only where the name column has room for name, badges and id; else the name over them
  // (in the settings window the table never has a page's width)
  const inside = useContext(InSettings);
  const roomy = useMinWidth(1440) && !inside;
  const columns: DataTableColumn<ApiKey>[] = [
    {
      id: "name",
      header: t("keys.table.name"),
      resizable: false,
      cell: (k) => (
        <div className="min-w-0">
          <ModelEntity
            layout={roomy ? "inline" : "stacked"}
            name={k.name}
            icon={
              <IconTile size={28} shape="circle">
                <KeyRound size={14} />
              </IconTile>
            }
            id={`${k.prefix}…`}
          />
          {/* on their own line: beside the name they left it two letters in the settings window */}
          <span className="mt-1 flex flex-wrap gap-1 pl-9">
            {k.scopes.map((s) => (
              <Badge key={s} className="whitespace-nowrap">
                {t(`keys.scope.${s}`)}
              </Badge>
            ))}
            {k.requestClass === "background" && (
              <Badge className="whitespace-nowrap">
                {t("keys.class.background")}
              </Badge>
            )}
            {k.quotas.max_concurrent != null && (
              <Badge className="whitespace-nowrap">
                {t("keys.table.concurrent", { n: k.quotas.max_concurrent })}
              </Badge>
            )}
          </span>
        </div>
      ),
    },
    {
      id: "requests",
      header: t("keys.table.requests"),
      align: "right",
      width: "content",
      cell: (k) => (
        <QuotaFigure
          used={k.window.requests}
          quota={k.quotas.requests_per_day}
          label={t("keys.table.requests")}
        />
      ),
    },
    {
      id: "tokens",
      header: t("keys.table.tokens"),
      align: "right",
      width: "content",
      cell: (k) => (
        <QuotaFigure
          used={k.window.tokens}
          quota={k.quotas.tokens_per_day}
          label={t("keys.table.tokens")}
        />
      ),
    },
    {
      id: "lastUsed",
      header: t("keys.table.lastUsed"),
      // a narrow card keeps the figures and drops this one, so nothing scrolls sideways
      hideBelow: 760,
      align: "right",
      width: "content",
      cell: (k) => (
        <span className="text-muted-foreground">
          {k.lastUsed == null
            ? "—"
            : relative(Math.max(0, Date.now() / 1000 - k.lastUsed))}
        </span>
      ),
    },
    {
      id: "expires",
      header: t("keys.table.expires"),
      align: "right",
      width: "content",
      cell: (k) =>
        k.expires == null ? (
          <span className="text-muted-foreground">{t("keys.never")}</span>
        ) : k.expired ? (
          <StatusIndicator
            status="offline"
            className="justify-end text-muted-foreground"
          >
            {t("keys.expired")}
          </StatusIndicator>
        ) : (
          // the date alone in the settings window and below 1280 px (the time is in the tooltip)
          <span title={dateTime(k.expires * 1000)}>
            <span className={inside ? "" : "xl:hidden"}>
              {dateOnly(k.expires * 1000)}
            </span>
            {!inside && (
              <span className="max-xl:hidden">
                {dateTime(k.expires * 1000)}
              </span>
            )}
          </span>
        ),
    },
    {
      id: "enabled",
      header: t("keys.table.enabled"),
      align: "center",
      width: "content",
      cell: (k) => (
        <Switch
          label={t("keys.toggleAria", { name: k.name })}
          checked={k.enabled}
          onCheckedChange={(on) => onToggle(k, on)}
        />
      ),
    },
    {
      id: "actions",
      header: <span className="sr-only">{t("keys.table.actions")}</span>,
      label: t("keys.table.actions"),
      align: "right",
      width: "content",
      cell: (k) => (
        <div className="flex items-center justify-end gap-0.5">
          <IconButton
            size="sm"
            label={`${t("keys.edit")} ${k.name}`}
            title={t("keys.edit")}
            icon={<Pencil />}
            onClick={() => onEdit(k)}
          />
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <IconButton
                size="sm"
                label={t("keys.moreActions", { name: k.name })}
                icon={<MoreHorizontal />}
              />
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <DropdownMenuItem onSelect={() => onRotate(k)}>
                <RotateCw size={14} />
                {t("keys.rotate.button")}
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                className="text-error"
                onSelect={() => onDelete(k)}
              >
                <Trash2 size={14} />
                {t("keys.delete.button")}
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      ),
    },
  ];
  return (
    <DataTable
      label={t("keys.table.aria")}
      columns={columns}
      rows={keys}
      rowProps={(k) => ({ "data-key-id": k.id })}
      rowLabel={(k) => k.name}
      rowHeight={52}
      columnMenu={false}
    />
  );
}

function KeyForm({
  target,
  onClose,
  onSubmit,
}: {
  target: ApiKey | "new" | null;
  onClose: () => void;
  onSubmit: (draft: KeyDraft) => Promise<void>;
}) {
  const locale = useLocale();
  const key = target && target !== "new" ? target : null;
  const [name, setName] = useState(key?.name ?? ""),
    [scopes, setScopes] = useState<Scope[]>(key?.scopes ?? ["infer"]),
    [quotas, setQuotas] = useState<Quotas>(key?.quotas ?? emptyQuotas()),
    [requestClass, setRequestClass] = useState<KeyClass>(
      key?.requestClass ?? "interactive",
    ),
    [expires, setExpires] = useState(epochToLocal(key?.expires ?? null)),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const toggle = (s: Scope, on: boolean) =>
    setScopes((cur) =>
      on ? [...new Set([...cur, s])] : cur.filter((x) => x !== s),
    );
  async function submit() {
    if (!name.trim()) return setError(t("keys.form.nameRequired"));
    if (!scopes.length) return setError(t("keys.form.scopeRequired"));
    setBusy(true);
    setError("");
    try {
      await onSubmit({
        name,
        scopes,
        quotas,
        requestClass,
        expires: localToEpoch(expires),
      });
    } catch (e) {
      setError(
        e instanceof AdminError ? e.message : t("settings.admin.error.network"),
      );
      setBusy(false);
    }
  }
  // YunUI's Dialog, not its Modal: the settings are a Dialog, and a Modal over one never gets the cursor
  return (
    <Dialog open={target !== null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        aria-describedby={undefined}
        closeLabel={t("settings.admin.dismiss")}
        className="max-h-[calc(100dvh-4rem)] overflow-y-auto"
      >
        <DialogHeader>
          <DialogTitle>
            {key ? t("keys.form.editTitle") : t("keys.form.createTitle")}
          </DialogTitle>
        </DialogHeader>
        <div className="space-y-4" data-testid="key-form">
          <Field label={t("keys.form.name")}>
            <Input
              value={name}
              maxLength={80}
              placeholder={t("keys.form.namePlaceholder")}
              onChange={(e) => setName(e.target.value)}
            />
          </Field>
          <Field label={t("keys.form.scopes")}>
            <div
              role="group"
              aria-label={t("keys.form.scopes")}
              className="space-y-2"
            >
              {SCOPES.map((s) => (
                <Field
                  key={s}
                  layout="check"
                  label={t(`keys.scope.${s}`)}
                  hint={t(`keys.scope.${s}Help`)}
                >
                  <Checkbox
                    checked={scopes.includes(s)}
                    onCheckedChange={(on) => toggle(s, on)}
                  />
                </Field>
              ))}
              {scopes.includes("admin") && (
                <p className="text-xs text-error">
                  {t("keys.form.adminWarning")}
                </p>
              )}
            </div>
          </Field>
          <div className="grid gap-3 sm:grid-cols-3">
            {QUOTA_FIELDS.map((f) => (
              <Field key={f} label={t(`keys.quota.${f}`)}>
                <NumberInput
                  min={0}
                  step={f === "max_concurrent" ? 1 : 100}
                  value={quotas[f] ?? 0}
                  labels={{
                    increment: t("settings.config.increment"),
                    decrement: t("settings.config.decrement"),
                  }}
                  onChange={(v) => setQuotas({ ...quotas, [f]: v || null })}
                />
              </Field>
            ))}
          </div>
          <p className="text-xs text-muted-foreground">
            {t("keys.form.quotaHelp")}
          </p>
          <Field label={t("keys.form.class")} hint={t("keys.class.help")}>
            <div>
              <SegmentedSelect
                options={KEY_CLASSES.map((c) => ({
                  value: c,
                  label: t(`keys.class.${c}`),
                }))}
                value={requestClass}
                onChange={setRequestClass}
              />
            </div>
          </Field>
          <Field label={t("keys.form.expires")}>
            <DatePicker
              withTime
              clearable
              className="sm:w-64"
              locale={locale}
              value={expires}
              onChange={setExpires}
              labels={{
                clear: t("keys.form.date.clear"),
                done: t("keys.form.date.done"),
                time: t("keys.form.date.time"),
                previous: t("keys.form.date.previous"),
                next: t("keys.form.date.next"),
                today: t("keys.form.date.today"),
              }}
            />
          </Field>
          {error && <Alert variant="error">{error}</Alert>}
        </div>
        <DialogFooter>
          <Button variant="ghost" size="sm" onClick={onClose}>
            {t("settings.admin.cancel")}
          </Button>
          <Button size="sm" disabled={busy} onClick={() => void submit()}>
            {key ? t("keys.form.save") : t("keys.form.create")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

function UsageChart({
  keys,
  usage,
  error,
}: {
  keys: ApiKey[];
  usage: UsageDay[];
  /** The usage read failed: say why instead of "no usage". */
  error: unknown;
}) {
  const [keyId, setKeyId] = useState("all"),
    [days, setDays] = useState<"7" | "14" | "30">("14");
  const series = useMemo(
    () => dailySeries(usage, keyId === "all" ? null : keyId, Number(days)),
    [usage, keyId, days],
  );
  const total = series.reduce((n, p) => n + p.requests, 0);
  const datum = (pick: (p: (typeof series)[number]) => number) =>
    series.map((p) => ({
      id: p.day,
      label: p.day.slice(5),
      title: p.day,
      value: pick(p),
    }));
  return (
    <div data-testid="keys-usage">
      <SettingsGroup
        title={t("keys.usage.title")}
        footer={t("keys.usage.description")}
      >
        <div className="flex flex-wrap items-center justify-end gap-3 pt-3">
          <Select value={keyId} onValueChange={setKeyId}>
            <SelectTrigger
              aria-label={t("keys.usage.keyAria")}
              className="w-44"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">{t("keys.usage.allKeys")}</SelectItem>
              {keys.map((k) => (
                <SelectItem key={k.id} value={k.id}>
                  {k.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <SegmentedSelect
            options={[
              { value: "7", label: t("keys.usage.days", { count: 7 }) },
              { value: "14", label: t("keys.usage.days", { count: 14 }) },
              { value: "30", label: t("keys.usage.days", { count: 30 }) },
            ]}
            value={days}
            onChange={setDays}
          />
        </div>
        {error != null ? (
          <StateMessage
            size="line"
            role="status"
            status="error"
            title={
              error instanceof AdminError
                ? error.message
                : t("settings.admin.error.network")
            }
            details={detailText(error)}
            detailsLabels={detailsLabels()}
          />
        ) : total === 0 ? (
          <p className="py-4 text-sm text-muted-foreground">
            {t("keys.usage.empty")}
          </p>
        ) : (
          <div className="grid gap-6 py-4">
            <div className="min-w-0">
              <p className="mb-2 text-xs text-muted-foreground">
                {t("keys.usage.requests")}
              </p>
              <Columns
                data={datum((p) => p.requests)}
                ariaLabel={t("keys.usage.requests")}
                formatValue={(v) => number(v, 0)}
                unit={t("keys.usage.requests")}
                height={160}
              />
            </div>
            <div className="min-w-0">
              <p className="mb-2 text-xs text-muted-foreground">
                {t("keys.usage.tokens")}
              </p>
              <Columns
                data={datum((p) => p.tokens)}
                ariaLabel={t("keys.usage.tokens")}
                formatValue={(v) => number(v, 0)}
                unit={t("keys.usage.tokens")}
                height={160}
              />
            </div>
          </div>
        )}
      </SettingsGroup>
    </div>
  );
}
