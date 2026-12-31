import { detailText } from "./errors.ts";
import { routeQuery } from "./route.ts";
import { detailsLabels } from "./copy-labels.ts";
import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { copyLabels } from "./copy-labels.ts";
import {
  GroupLabel,
  SettingsGroup,
  UnsavedBar,
} from "@yuhuanowo/yunui/patterns";
import {
  Button,
  confirm,
  EmptyState,
  Input,
  NumberInput,
  PasswordInput,
  ScrollFade,
  SearchInput,
  StateMessage,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  Alert,
  Badge,
  StatusIndicator,
  Switch,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
  Field,
  CopyField,
} from "@yuhuanowo/yunui";
import { RotateCcw } from "lucide-react";
import { ENTITY_CELL, TABLE_CLASS, breakable } from "./table-parts";
import { ApiError, requestJson, type Connection } from "./api";
import {
  AdminError,
  openapiUrl,
  findReloadRoute,
  patchConfig,
  reloadModel,
  summarizePatch,
  validationErrors,
  type PatchResult,
} from "./admin-settings-api";
import {
  appliesLabel,
  canReset,
  draftIsValid,
  draftsToSend,
  fieldText,
  experimentalNames,
  fieldKind,
  filterConfig,
  formatConfigValue,
  isChanged,
  parseConfig,
  shownValue,
  sourceLabel,
  stabilityLabel,
  withDraft,
  type ConfigPayload,
  type ConfigRow,
  type Drafts,
} from "./config-view";
import { has, t, tr } from "./i18n/index.ts";
import { Details } from "./Details";
import { RestartControl } from "./Service";
import { useMinWidth } from "./ui";
import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { Unread } from "./settings/unread";

/** Effective settings from GET /v1/yunshu/config, editable through PATCH (admin). */
/** The localized description of a registry setting; a setting this console predates keeps the engine's own text. */
// i18n-keys: settingdesc.
const describe = (row: { name: string; description: string }) =>
  has(`settingdesc.${row.name}`)
    ? tr(`settingdesc.${row.name}`)
    : row.description;

/** `name` in a description is set as code, not printed with its backticks. */
const withCode = (text: string) =>
  text.split("`").map((part, i) =>
    i % 2 ? (
      <code key={i} className="font-mono text-foreground">
        {part}
      </code>
    ) : (
      part
    ),
  );

/**
 * A warning of the engine in the page's language. `GET /v1/yunshu/config` sends finished English sentences only; the
 * one about an unknown name is taken apart here, any other stands as it came, under a line that says what it is.
 */
function ConfigWarning({ text }: { text: string }) {
  const m =
    /^(\w+) is not a Yunshu setting and is ignored(?: \(did you mean (.+)\?\))?$/.exec(
      text,
    );
  if (!m)
    return (
      <div>
        {t("settings.config.invalidFile")}
        <Details label={t("common.details")}>
          <p className="mt-1 whitespace-pre-wrap break-words">{text}</p>
        </Details>
      </div>
    );
  return (
    <p className="break-words">
      {m[2]
        ? t("settings.config.unknownNameHint", { name: m[1], names: m[2] })
        : t("settings.config.unknownName", { name: m[1] })}
    </p>
  );
}

export function ConfigView({
  connection,
  loadedModels = [],
}: {
  connection: Connection;
  /** Ids of the loaded models, for the 「重新載入模型」 action. */
  loadedModels?: string[];
}) {
  const [data, setData] = useState<ConfigPayload | null>(null),
    [state, setState] = useState<"loading" | "ok" | "missing" | "error">(
      "loading",
    ),
    [failure, setFailure] = useState<unknown>(null),
    [query, setQuery] = useState(() => routeQuery().get("q") ?? ""),
    [changedOnly, setChangedOnly] = useState(false),
    [all, setAll] = useState(false),
    [version, setVersion] = useState(0),
    [drafts, setDrafts] = useState<Drafts>({}),
    [errors, setErrors] = useState<Record<string, string>>({}),
    [busy, setBusy] = useState<"" | "preview" | "save">(""),
    [saveFailure, setSaveFailure] = useState<AdminError | null>(null),
    [result, setResult] = useState<PatchResult | null>(null);
  const wide = useMinWidth(768);
  const keyEpoch = useAdminKeyEpoch();
  useEffect(() => {
    const controller = new AbortController();
    setState((s) => (s === "ok" ? s : "loading"));
    void requestJson<unknown>(connection, "/yunshu/config", {
      signal: controller.signal,
      search: { include: all ? "all" : "stable" },
    })
      .then((payload) => {
        if (controller.signal.aborted) return;
        const parsed = parseConfig(payload);
        if (!parsed) throw new ApiError(t("diagnostics.config.badShape"));
        setData(parsed);
        setState("ok");
      })
      .catch((e) => {
        if (controller.signal.aborted) return;
        setFailure(e);
        setState(
          e instanceof ApiError && e.status === 404 ? "missing" : "error",
        );
      });
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, all, version, keyEpoch]);
  const rows = useMemo(
    () => filterConfig(data?.rows ?? [], query, changedOnly),
    [data, query, changedOnly],
  );
  const changed = (data?.rows ?? []).filter(isChanged).length;
  const byName = useMemo(
    () => new Map((data?.rows ?? []).map((r) => [r.name, r])),
    [data],
  );
  const dirty = Object.keys(drafts);
  const invalid = dirty.filter((n) => {
    const row = byName.get(n);
    return row ? !draftIsValid(row, drafts[n]) : false;
  });
  const experimental = experimentalNames(data?.rows ?? [], drafts);
  const sensitive = (data?.rows ?? [])
    .filter((r) => r.sensitive && r.name in drafts)
    .map((r) => r.name);

  function edit(row: ConfigRow, value: unknown) {
    setDrafts((d) => withDraft(d, row, value));
    setErrors((e) => {
      if (!(row.name in e)) return e;
      const { [row.name]: _drop, ...rest } = e;
      void _drop;
      return rest;
    });
    setResult(null);
  }

  async function submit(dryRun: boolean, confirmed = false, sure = false) {
    /** A dangerous save asks first, naming the settings. */
    const ask = (title: string, body: string, names: string[], yes: string) =>
      confirm({
        variant: "warning",
        title,
        message: (
          <span>
            {body}
            <span className="mt-2 block break-all font-mono text-xs">
              {names.join(", ")}
            </span>
          </span>
        ),
        confirmText: yes,
        cancelText: t("settings.admin.cancel"),
      });
    if (!dryRun && experimental.length && !confirmed) {
      const yes = await ask(
        t("settings.config.experimentalTitle"),
        t("settings.config.experimentalBody"),
        experimental,
        t("settings.config.experimentalConfirm"),
      );
      if (yes) await submit(dryRun, true, sure);
      return;
    }
    if (!dryRun && sensitive.length && !sure) {
      const yes = await ask(
        t("settings.config.sensitiveTitle"),
        t("settings.config.sensitiveBody"),
        sensitive,
        t("settings.config.sensitiveConfirm"),
      );
      if (yes) await submit(dryRun, true, true);
      return;
    }
    setBusy(dryRun ? "preview" : "save");
    setSaveFailure(null);
    setErrors({});
    try {
      const out = await patchConfig(
        connection,
        draftsToSend(data?.rows ?? [], drafts),
        {
          dryRun,
          confirmExperimental: experimental.length > 0,
        },
      );
      setResult(out);
      if (!dryRun) {
        setDrafts({});
        setVersion((v) => v + 1);
      }
    } catch (e) {
      const mapped = validationErrors(e);
      setErrors(mapped);
      setSaveFailure(
        e instanceof AdminError
          ? e
          : new AdminError(0, "network", t("settings.admin.error.network")),
      );
    } finally {
      setBusy("");
    }
  }

  const unsupported = saveFailure?.unsupported === true;
  const denied =
    failure instanceof ApiError &&
    (failure.status === 401 || failure.status === 403);
  const summary =
    state === "ok"
      ? t("diagnostics.config.description", {
          count: data?.rows.length ?? 0,
          changed,
        })
      : t("diagnostics.config.descriptionShort");
  const body = (
    <>
      {state === "missing" && (
        <EmptyState
          size="inline"
          title={t("diagnostics.config.missing.title")}
          description={t("diagnostics.config.missing.description")}
        />
      )}
      {state === "error" && denied && (
        <div className="py-3">
          <Unread
            kind="denied"
            loading=""
            title={t("service.unavailable.denied.title")}
            description={t("service.unavailable.denied.description")}
            baseUrl={connection.baseUrl}
          />
        </div>
      )}
      {state === "error" && !denied && (
        <div className="py-3">
          <StateMessage
            size="line"
            role="status"
            status="error"
            title={
              failure instanceof ApiError
                ? failure.publicMessage
                : t("diagnostics.config.error")
            }
            details={detailText(failure)}
            detailsLabels={detailsLabels()}
          />
          <Button
            size="sm"
            variant="secondary"
            className="mt-2"
            onClick={() => setVersion((v) => v + 1)}
          >
            {t("common.retry")}
          </Button>
        </div>
      )}
      {state === "loading" && (
        <StateMessage
          status="loading"
          size="line"
          title={t("diagnostics.config.loading")}
        />
      )}
      {state === "ok" && data && (
        <>
          <div className="flex flex-wrap items-center gap-4 py-3">
            <div className="w-full sm:max-w-sm">
              <SearchInput
                size="sm"
                aria-label={t("diagnostics.config.search.aria")}
                placeholder={t("diagnostics.config.search.placeholder")}
                clearLabel={t("work.settings.clear")}
                value={query}
                onChange={setQuery}
              />
            </div>
            <span className="flex items-center gap-2 text-xs text-muted-foreground">
              <Switch
                label={t("diagnostics.config.changedOnly")}
                checked={changedOnly}
                onCheckedChange={setChangedOnly}
              />
              {t("diagnostics.config.changedOnly")}
            </span>
            <span className="flex items-center gap-2 text-xs text-muted-foreground">
              <Switch
                label={t("diagnostics.config.includeAll")}
                checked={all}
                onCheckedChange={setAll}
              />
              {t("diagnostics.config.includeAll")}
            </span>
            {all && (
              <span className="text-xs text-muted-foreground">
                {t("diagnostics.config.experimental", {
                  count: data.experimentalCount,
                  max: data.experimentalMax,
                })}
              </span>
            )}
          </div>
          {data.warnings.length > 0 && (
            <div className="pb-3">
              <Alert variant="warning">
                {data.warnings.map((w) => (
                  <ConfigWarning key={w} text={w} />
                ))}
              </Alert>
            </div>
          )}
          {result && (
            <SaveSummary
              connection={connection}
              result={result}
              loadedModels={loadedModels}
              onDismiss={() => setResult(null)}
            />
          )}
          {saveFailure && (
            <div className="pb-3" data-testid="config-save-error">
              <Alert
                variant="warning"
                title={
                  Object.keys(errors).length
                    ? t("settings.config.invalidCount", {
                        count: Object.keys(errors).length,
                      })
                    : unsupported
                      ? t("settings.config.unsupported")
                      : saveFailure.message
                }
              >
                {unsupported ? t("settings.config.unsupportedHelp") : null}
              </Alert>
            </div>
          )}
          <ScrollFade className="max-h-[40rem] overflow-auto">
            <div className="max-md:px-3">
              <Table
                scrollLabel={t("diagnostics.config.table.aria")}
                // stacked on a phone it is a list: as a table it took the width of its widest field and was cut
                className={`max-md:block max-md:[&>tbody]:block ${TABLE_CLASS}`}
                responsive
              >
                <Thead>
                  <Tr>
                    <Th className="w-full">
                      {t("diagnostics.config.table.name")}
                    </Th>
                    <Th>{t("diagnostics.config.table.value")}</Th>
                    <Th className="text-center w-[1%] whitespace-nowrap">
                      {t("settings.config.applies")}
                    </Th>
                    <Th className="hidden text-center sm:table-cell w-[1%] whitespace-nowrap">
                      {t("diagnostics.config.table.source")}
                    </Th>
                  </Tr>
                </Thead>
                <Tbody>
                  {rows.map((row) => (
                    <ConfigRowView
                      key={row.name}
                      row={row}
                      drafts={drafts}
                      error={errors[row.name]}
                      onEdit={(v) => edit(row, v)}
                    />
                  ))}
                </Tbody>
              </Table>
            </div>
          </ScrollFade>
          {!rows.length && (
            <EmptyState size="inline" title={t("diagnostics.config.empty")} />
          )}
        </>
      )}
    </>
  );
  return (
    <div data-testid="config-view">
      {/* on a phone the table is a card for each row: a card around them was a card in a card */}
      {wide && state === "ok" ? (
        <SettingsGroup
          title={t("diagnostics.config.title")}
          footer={summary}
          className="min-w-0"
        >
          {body}
        </SettingsGroup>
      ) : (
        <section className="min-w-0">
          <GroupLabel title={t("diagnostics.config.title")} />
          {body}
          {/* a label cuts a long line short: the count stands under the list, as a group's footnote does */}
          <p className="m-0 px-1 pt-2 text-xs text-muted-foreground">
            {summary}
          </p>
        </section>
      )}
      {/* what there is to do with a change: YunUI's bar, which stays in view over the long table */}
      <UnsavedBar
        count={dirty.length}
        open={dirty.length > 0}
        // sticky measures from inside the page's bottom padding, which already clears the capsules: this puts the
        // bar just above them (on a phone, which has none, just above the edge)
        className="bottom-[-0.5rem] sm:bottom-[-1.5rem]"
        saving={busy === "save"}
        error={saveFailure ? saveFailure.message : undefined}
        saveDisabled={invalid.length > 0 || busy !== ""}
        onSave={() => void submit(false)}
        onDiscard={() => {
          setDrafts({});
          setErrors({});
          setSaveFailure(null);
        }}
        labels={{
          unsaved: (count) => t("settings.config.pending", { count }),
          unsavedChanges: t("settings.config.pending", { count: dirty.length }),
          save: t("settings.config.save"),
          saving: t("settings.config.saving"),
          retry: t("settings.config.save"),
          discard: t("settings.config.discard"),
        }}
        actions={
          <Button
            size="sm"
            variant="secondary"
            disabled={invalid.length > 0 || busy !== ""}
            title={invalid.length ? t("settings.config.fixFirst") : undefined}
            onClick={() => void submit(true)}
          >
            {busy === "preview"
              ? t("settings.config.previewing")
              : t("settings.config.preview")}
          </Button>
        }
      />
    </div>
  );
}

/**
 * A setting's description at two lines: some are a dozen lines long (the whole story of a flag) and made the row enormous. The full text is
 * the tooltip, and a click or Enter / Space on the clamped text opens it in place (a touch screen has no tooltip) and closes it again.
 */
function ClampedText({
  text,
  children,
}: {
  text: string;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const [clamped, setClamped] = useState(false);
  const ref = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (el && !open) setClamped(el.scrollHeight > el.clientHeight + 1);
  });
  const toggle = clamped || open;
  return (
    <span
      ref={ref}
      title={text}
      data-clamped={clamped ? "" : undefined}
      role={toggle ? "button" : undefined}
      tabIndex={toggle ? 0 : undefined}
      aria-expanded={toggle ? open : undefined}
      onClick={() => toggle && setOpen((v) => !v)}
      onKeyDown={(e) => {
        if (toggle && (e.key === "Enter" || e.key === " ")) {
          e.preventDefault();
          setOpen((v) => !v);
        }
      }}
      className={`mt-0.5 break-words text-xs text-muted-foreground ${open ? "block" : "line-clamp-2"} ${toggle ? "cursor-pointer" : ""}`}
    >
      {children}
    </span>
  );
}

function ConfigRowView({
  row,
  drafts,
  error,
  onEdit,
}: {
  row: ConfigRow;
  drafts: Drafts;
  error?: string;
  onEdit: (value: unknown) => void;
}) {
  const edited = row.name in drafts;
  const forced = row.source === "env" || row.source === "cli";
  const applies = appliesLabel(row.applies);
  return (
    <Tr
      data-name={row.name}
      data-dirty={edited ? "true" : undefined}
      data-changed={isChanged(row) ? "true" : undefined}
      // stacked on a phone, every card is outlined (the table drops the last row's line)
      className={`max-md:border! ${edited ? "bg-muted/60" : ""}`}
    >
      <Td
        label={t("diagnostics.config.table.name")}
        className={`${ENTITY_CELL} max-md:max-w-none`}
      >
        <div
          className="min-w-0"
          title={`${row.name} · ${t("diagnostics.config.table.default")} ${formatConfigValue(row.default)}`}
        >
          <div className="flex min-w-0 items-center gap-1.5">
            <span className="min-w-0 break-words font-mono text-xs font-medium">
              {breakable(row.name)}
            </span>
            {row.stability !== "stable" && (
              <Badge
                variant="warning"
                className="shrink-0"
                title={t("diagnostics.config.table.stability")}
              >
                {stabilityLabel(row.stability)}
              </Badge>
            )}
          </div>
          <ClampedText
            text={`${t("diagnostics.config.table.default")} ${formatConfigValue(row.default)}${describe(row) ? ` · ${describe(row).replaceAll("`", "")}` : ""}`}
          >
            {t("diagnostics.config.table.default")}{" "}
            <span className="font-mono">{formatConfigValue(row.default)}</span>
            {describe(row) && (
              <>
                {" · "}
                {withCode(describe(row))}
              </>
            )}
          </ClampedText>
        </div>
      </Td>
      <Td label={t("diagnostics.config.table.value")} className="sm:min-w-56">
        <div className="flex items-center gap-2">
          <div className="min-w-0 flex-1">
            <RowControl row={row} drafts={drafts} onEdit={onEdit} />
          </div>
          {!row.readOnly && (canReset(row) || edited) && (
            <Button
              size="sm"
              variant="ghost"
              type="button"
              aria-label={t("settings.config.resetAria", { name: row.name })}
              title={t("settings.config.reset")}
              onClick={() => onEdit(null)}
              disabled={drafts[row.name] === null}
            >
              <RotateCcw size={13} />
            </Button>
          )}
        </div>

        {drafts[row.name] === null && (
          <p className="mt-1 text-xs">{t("settings.config.willReset")}</p>
        )}
        {error && (
          <p role="alert" className="mt-1 text-xs text-error">
            {error}
          </p>
        )}
        {forced && (
          <p className="mt-1 text-xs text-muted-foreground">
            {row.source === "env"
              ? t("settings.config.overriddenEnv", { name: row.name })
              : t("settings.config.overriddenCli")}
          </p>
        )}
      </Td>
      <Td
        label={t("settings.config.applies")}
        className="text-center max-md:text-left"
      >
        {applies && (
          <span
            // when a change counts is a fact, not a state; it asks for attention only once there is such a change
            className={`whitespace-nowrap text-xs ${edited && row.applies === "restart" ? "text-warning" : "text-muted-foreground"}`}
          >
            {applies}
          </span>
        )}
      </Td>
      <Td
        label={t("diagnostics.config.table.source")}
        className="hidden whitespace-nowrap text-center sm:table-cell max-md:text-left"
      >
        <span
          className={`text-xs ${row.source === "default" ? "text-muted-foreground" : "font-medium"}`}
        >
          {sourceLabel(row.source)}
        </span>
      </Td>
    </Tr>
  );
}

function RowControl({
  row,
  drafts,
  onEdit,
}: {
  row: ConfigRow;
  drafts: Drafts;
  onEdit: (value: unknown) => void;
}) {
  const value = shownValue(row, drafts);
  const kind = fieldKind(row);
  const label = row.name;
  if (row.readOnly)
    return (
      <div>
        <span className="break-all font-mono text-xs">
          {formatConfigValue(row.value)}
        </span>
        <p className="mt-1 text-xs text-muted-foreground">
          {t("settings.config.readOnlyHost")}
        </p>
      </div>
    );
  if (kind === "bool")
    return (
      <Switch
        label={label}
        checked={value === true || value === "true"}
        onCheckedChange={onEdit}
      />
    );
  if (kind === "enum")
    return (
      <Select
        value={value == null ? undefined : String(value)}
        onValueChange={onEdit}
      >
        <SelectTrigger aria-label={label} className="w-full">
          <SelectValue placeholder={t("diagnostics.config.value.unset")} />
        </SelectTrigger>
        <SelectContent>
          {row.choices.map((c) => (
            <SelectItem key={c} value={c}>
              {c}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    );
  if (kind === "number")
    return (
      <NumberInput
        aria-label={label}
        value={typeof value === "number" ? value : undefined}
        min={row.minimum ?? undefined}
        step={row.type === "int" ? 1 : 0.1}
        placeholder={t("diagnostics.config.value.unset")}
        labels={{
          increment: t("settings.config.increment"),
          decrement: t("settings.config.decrement"),
        }}
        onChange={onEdit}
      />
    );
  if (kind === "secret")
    return (
      <div className="flex items-center gap-2">
        <PasswordInput
          aria-label={label}
          autoComplete="new-password"
          value={
            typeof drafts[row.name] === "string" ? String(drafts[row.name]) : ""
          }
          placeholder={
            row.value
              ? t("settings.config.secretSet")
              : t("settings.config.secretUnset")
          }
          labels={{
            show: t("settings.connection.showToken"),
            hide: t("settings.connection.hideToken"),
          }}
          onChange={(e) => onEdit(e.target.value)}
        />
      </div>
    );
  return (
    <Input
      aria-label={label}
      className="font-mono"
      value={fieldText(value)}
      placeholder={t("diagnostics.config.value.unset")}
      onChange={(e) => onEdit(e.target.value)}
    />
  );
}

/** What a save (or a preview) did, and the one action still needed. */
function SaveSummary({
  connection,
  result,
  loadedModels,
  onDismiss,
}: {
  connection: Connection;
  result: PatchResult;
  loadedModels: string[];
  onDismiss: () => void;
}) {
  const sum = summarizePatch(result);
  const [canReload, setCanReload] = useState(false),
    [reloadState, setReloadState] = useState<
      "idle" | "busy" | "done" | "failed"
    >("idle");
  const needsReload = sum.needsReload.length > 0;
  useEffect(() => {
    if (!needsReload || result.dryRun) return;
    const controller = new AbortController();
    void fetch(openapiUrl(connection), {
      signal: controller.signal,
      headers: connection.token.trim()
        ? { Authorization: `Bearer ${connection.token.trim()}` }
        : undefined,
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((doc) => setCanReload(findReloadRoute(doc)))
      .catch(() => setCanReload(false));
    return () => controller.abort();
  }, [needsReload, result.dryRun, connection]);
  async function reload() {
    setReloadState("busy");
    try {
      for (const id of loadedModels) await reloadModel(connection, id);
      setReloadState("done");
    } catch {
      setReloadState("failed");
    }
  }
  const parts: string[] = [];
  if (sum.applied.length)
    parts.push(t("settings.config.sum.applied", { count: sum.applied.length }));
  if (sum.needsReload.length)
    parts.push(
      t("settings.config.sum.reload", { count: sum.needsReload.length }),
    );
  if (sum.needsRestart.length)
    parts.push(
      t("settings.config.sum.restart", { count: sum.needsRestart.length }),
    );
  if (sum.overridden.length)
    parts.push(
      t("settings.config.sum.overridden", { count: sum.overridden.length }),
    );
  const needsAction = sum.needsReload.length + sum.needsRestart.length > 0;
  return (
    <div className="space-y-3 pb-3" data-testid="config-summary">
      <Alert
        variant={needsAction || sum.overridden.length ? "warning" : "success"}
        title={
          result.dryRun
            ? t("settings.config.sum.previewTitle")
            : t("settings.config.sum.title")
        }
        onDismiss={onDismiss}
        dismissLabel={t("settings.admin.dismiss")}
      >
        {parts.join(" · ")}
      </Alert>
      {sum.overridden.length > 0 && (
        <ul className="space-y-1 text-xs text-muted-foreground">
          {sum.overridden.map((o) => (
            <li key={o.name} className="flex flex-wrap gap-x-2">
              <span className="font-mono">{o.name}</span>
              {o.source === "env"
                ? t("settings.config.overriddenEnv", { name: o.name })
                : t("settings.config.overriddenCli")}
            </li>
          ))}
        </ul>
      )}
      {!result.dryRun && needsReload && (
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <span className="text-muted-foreground">
            {t("settings.config.sum.reloadHelp")}
          </span>
          {canReload && loadedModels.length > 0 && (
            <Button
              size="sm"
              variant="secondary"
              disabled={reloadState === "busy"}
              onClick={() => void reload()}
            >
              {t("settings.config.reloadModel")}
            </Button>
          )}
          {reloadState === "done" && (
            <span role="status">{t("settings.config.reloaded")}</span>
          )}
          {reloadState === "failed" && (
            <span role="alert" className="text-error">
              {t("settings.config.reloadFailed")}
            </span>
          )}
        </div>
      )}
      {!result.dryRun && sum.needsRestart.length > 0 && (
        <div className="space-y-2">
          <p className="text-sm text-muted-foreground">
            {t("settings.config.sum.restartHelp")}
          </p>
          {result.restart?.available ? (
            <RestartControl connection={connection} />
          ) : (
            result.restart?.manual && (
              <Field label={t("settings.config.manualRestart")}>
                <CopyField
                  value={result.restart.manual}
                  labels={copyLabels()}
                />
              </Field>
            )
          )}
        </div>
      )}
    </div>
  );
}
