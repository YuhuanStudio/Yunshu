import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { copyLabels } from "./copy-labels.ts";
import { useRouteAction } from "./useRouteAction";
import { PageHead } from "./PageHead";
import { DocLink } from "./docs/DocLink";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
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
  Modal,
  NumberInput,
  Progress,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  StatusIndicator,
  Switch,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
  ScrollFade,
  Tag,
  IconTile,
  Field,
  CopyField,
  DatePicker,
} from "@yuhuanowo/yunui";
import { Banner, DashboardPage } from "@yuhuanowo/yunui/patterns";
import {
  BarChart3,
  KeyRound,
  MoreHorizontal,
  Pencil,
  Plus,
  RotateCw,
  Trash2,
  TriangleAlert,
} from "lucide-react";
import { IDBadge } from "@yuhuanowo/yunui/model";
import { ENTITY_CELL, Entity, NUM_CELL, TABLE_CLASS } from "./table-parts";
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
import { ErrorNote } from "./error-note";
import { t, useLocale } from "./i18n/index.ts";
import {
  SectionCard,
  UnavailableNotice,
  dateOnly,
  dateTime,
  number,
  relative,
  useMinWidth,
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
  const wide = useMinWidth(768),
    keyEpoch = useAdminKeyEpoch();
  useLocale();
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
      <PageHead
        title={t("keys.title")}
        description={t("keys.description")}
        actions={
          phase === "ok"
            ? [
                {
                  key: "create",
                  primary: true,
                  emphasis: true,
                  icon: <Plus size={14} />,
                  label: t("keys.create"),
                  onSelect: () => setEditing("new"),
                },
              ]
            : []
        }
      />
      <DocLink slug="api/overview" label={t("docs.link.keys")} />
      {phase === "loading" && (
        <p role="status" className="text-sm text-muted-foreground">
          {t("keys.loading")}
        </p>
      )}
      {(phase === "unsupported" || phase === "denied" || phase === "error") && (
        <UnavailableNotice
          title={t(`keys.unavailable.${phase}.title`)}
          description={t(`keys.unavailable.${phase}.description`)}
          adminKey={phase === "denied" ? connection.baseUrl : undefined}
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
      {notice && (
        <p role="alert" className="text-sm text-error">
          {notice}
        </p>
      )}
      {phase === "ok" && problem && (
        <div data-testid="keys-problem">
          <Banner
            tone="warning"
            icon={<TriangleAlert size={16} />}
            title={t(`keys.problem.${problem.reason}`)}
            description={t("keys.problem.recover", { path: problem.path })}
          />
        </div>
      )}
      {phase === "ok" && (
        <>
          <SectionCard
            icon={KeyRound}
            title={t("keys.list.title")}
            description={t("keys.list.description", { count: keys.length })}
            className="min-w-0 overflow-hidden"
            bodyClassName="p-0"
            data-testid="keys-list"
          >
            {keys.length === 0 ? (
              <EmptyState
                size="inline"
                title={t("keys.empty.title")}
                description={t("keys.empty.description")}
              />
            ) : wide ? (
              <ScrollFade className="overflow-auto">
                <Table
                  scrollLabel={t("keys.table.aria")}
                  className={TABLE_CLASS}
                >
                  <Thead>
                    <Tr>
                      <Th className={ENTITY_CELL}>{t("keys.table.name")}</Th>
                      <Th className="w-[1%] whitespace-nowrap" align="right">
                        {t("keys.table.requests")}
                      </Th>
                      <Th className="w-[1%] whitespace-nowrap" align="right">
                        {t("keys.table.tokens")}
                      </Th>
                      <Th className="w-[1%] whitespace-nowrap" align="right">
                        {t("keys.table.lastUsed")}
                      </Th>
                      <Th className="w-[1%] whitespace-nowrap" align="right">
                        {t("keys.table.expires")}
                      </Th>
                      <Th className="text-center w-[1%] whitespace-nowrap">
                        {t("keys.table.enabled")}
                      </Th>
                      <Th className="w-[1%] whitespace-nowrap">
                        <span className="sr-only">
                          {t("keys.table.actions")}
                        </span>
                      </Th>
                    </Tr>
                  </Thead>
                  <Tbody>
                    {keys.map((k) => (
                      <KeyRow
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
                  </Tbody>
                </Table>
              </ScrollFade>
            ) : (
              <ul
                className="divide-y divide-border/60"
                data-testid="keys-cards"
              >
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
              </ul>
            )}
          </SectionCard>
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
      <Banner
        tone="warning"
        icon={<TriangleAlert size={16} />}
        title={
          what === "create"
            ? t("keys.secret.titleCreate", { name: made.key.name })
            : t("keys.secret.titleRotate", { name: made.key.name })
        }
      />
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
          className="mt-1 h-1"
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
    <li data-key-id={k.id} className="space-y-3 px-4 py-4">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <span className="block text-sm font-medium">{k.name}</span>
          <span className="font-mono text-xs text-muted-foreground">
            {k.prefix}…
          </span>
        </div>
        <Switch
          label={t("keys.toggleAria", { name: k.name })}
          checked={k.enabled}
          onCheckedChange={onToggle}
        />
      </div>
      <span className="flex flex-wrap gap-1">
        {k.scopes.map((s) => (
          <Tag key={s} className="whitespace-nowrap">
            {t(`keys.scope.${s}`)}
          </Tag>
        ))}
        {k.requestClass === "background" && (
          <Tag className="whitespace-nowrap">{t("keys.class.background")}</Tag>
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
    </li>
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
    <div className="relative ml-auto w-fit min-w-24">
      <div>
        {number(used, 0)}{" "}
        <span className="text-xs text-muted-foreground">
          {quota ? `/ ${number(quota, 0)}` : t("keys.unlimited")}
        </span>
      </div>
      {fill != null && (
        <Progress
          className="absolute left-0 right-0 top-full mt-1 h-1"
          value={Math.min(100, fill * 100)}
          label={label}
        />
      )}
    </div>
  );
}

function KeyRow({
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
    <Tr data-key-id={k.id}>
      <Td label={t("keys.table.name")} className={ENTITY_CELL}>
        <Entity
          icon={
            <IconTile size="sm" shape="circle">
              <KeyRound size={14} />
            </IconTile>
          }
          name={k.name}
          badges={[
            ...k.scopes.map((s) => (
              <Badge
                key={s}
                variant="default"
                className="shrink-0 whitespace-nowrap"
              >
                {t(`keys.scope.${s}`)}
              </Badge>
            )),
            ...(k.requestClass === "background"
              ? [
                  <Badge
                    key="background"
                    variant="default"
                    className="shrink-0 whitespace-nowrap"
                  >
                    {t("keys.class.background")}
                  </Badge>,
                ]
              : []),
          ]}
          id={<IDBadge text={`${k.prefix}…`} truncate />}
        />
      </Td>
      <Td label={t("keys.table.requests")} className={NUM_CELL}>
        <QuotaFigure
          used={k.window.requests}
          quota={k.quotas.requests_per_day}
          label={t("keys.table.requests")}
        />
      </Td>
      <Td label={t("keys.table.tokens")} className={NUM_CELL}>
        <QuotaFigure
          used={k.window.tokens}
          quota={k.quotas.tokens_per_day}
          label={t("keys.table.tokens")}
        />
      </Td>
      <Td
        label={t("keys.table.lastUsed")}
        className={`${NUM_CELL} text-muted-foreground`}
      >
        {k.lastUsed == null
          ? "—"
          : relative(Math.max(0, Date.now() / 1000 - k.lastUsed))}
      </Td>
      <Td label={t("keys.table.expires")} className={NUM_CELL}>
        {k.expires == null ? (
          <span className="text-muted-foreground">{t("keys.never")}</span>
        ) : k.expired ? (
          <StatusIndicator
            status="offline"
            className="justify-end gap-1.5 text-xs text-muted-foreground"
          >
            {t("keys.expired")}
          </StatusIndicator>
        ) : (
          // the date alone below 1280 px: the whole table has to fit the card (the time is in the tooltip)
          <span title={dateTime(k.expires * 1000)}>
            <span className="xl:hidden">{dateOnly(k.expires * 1000)}</span>
            <span className="max-xl:hidden">{dateTime(k.expires * 1000)}</span>
          </span>
        )}
      </Td>
      <Td label={t("keys.table.enabled")} className="text-center">
        <div className="flex justify-center">
          <Switch
            label={t("keys.toggleAria", { name: k.name })}
            checked={k.enabled}
            onCheckedChange={onToggle}
          />
        </div>
      </Td>
      <Td className="w-px whitespace-nowrap pl-1 text-right">
        <div className="flex items-center justify-end gap-0.5">
          <Button
            size="icon"
            variant="ghost"
            className="shrink-0 h-8 w-8"
            aria-label={`${t("keys.edit")} ${k.name}`}
            title={t("keys.edit")}
            onClick={onEdit}
          >
            <Pencil size={14} />
          </Button>
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button
                size="icon"
                variant="ghost"
                className="shrink-0 h-8 w-8"
                aria-label={t("keys.moreActions", { name: k.name })}
              >
                <MoreHorizontal size={16} />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <DropdownMenuItem onSelect={onRotate}>
                <RotateCw size={14} />
                {t("keys.rotate.button")}
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem className="text-error" onSelect={onDelete}>
                <Trash2 size={14} />
                {t("keys.delete.button")}
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </Td>
    </Tr>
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
  return (
    <Modal
      isOpen={target !== null}
      onClose={onClose}
      title={key ? t("keys.form.editTitle") : t("keys.form.createTitle")}
      footer={
        <div className="flex justify-end gap-2">
          <Button variant="secondary" onClick={onClose}>
            {t("settings.admin.cancel")}
          </Button>
          <Button disabled={busy} onClick={() => void submit()}>
            {key ? t("keys.form.save") : t("keys.form.create")}
          </Button>
        </div>
      }
    >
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
        {error && (
          <p role="alert" className="text-sm text-error">
            {error}
          </p>
        )}
      </div>
    </Modal>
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
    <SectionCard
      icon={BarChart3}
      title={t("keys.usage.title")}
      description={t("keys.usage.description")}
      data-testid="keys-usage"
      action={
        <div className="flex flex-wrap items-center gap-3">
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
      }
    >
      {error != null ? (
        <ErrorNote
          className="pt-4"
          message={
            error instanceof AdminError
              ? error.message
              : t("settings.admin.error.network")
          }
          error={error}
        />
      ) : total === 0 ? (
        <p className="pt-4 text-sm text-muted-foreground">
          {t("keys.usage.empty")}
        </p>
      ) : (
        <div className="grid gap-6 pt-4">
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
    </SectionCard>
  );
}
