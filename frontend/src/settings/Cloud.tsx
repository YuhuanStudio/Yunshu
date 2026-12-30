import { useContext, useEffect, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import {
  Badge,
  Button,
  Checkbox,
  Chip,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  IconButton,
  Input,
  Kbd,
  ListItem,
  PasswordInput,
  Picker,
  SearchInput,
  Segmented,
  StateMessage,
  StatusIndicator,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  Textarea,
} from "@yuhuanowo/yunui";
import { YunUIProvider } from "@yuhuanowo/yunui/adapters";
import {
  CapabilityBadge,
  DisclosureCard,
  GroupLabel,
  SettingRow,
  SettingsGroup,
} from "@yuhuanowo/yunui/patterns";
import { ModelEntity } from "@yuhuanowo/yunui/model";
import {
  ArrowLeft,
  ArrowUpRight,
  ChevronDown,
  Plus,
  RefreshCw,
  Trash2,
  X,
} from "lucide-react";
import { t, tr, useLocale } from "../i18n/index.ts";
import { useLocalStore } from "../local-store.ts";
import LocalModelIcon from "../LocalModelIcon";
import { notYet } from "../not-yet.ts";
import {
  providers,
  safeAddress,
  serviceOf,
  type Provider,
  type ProviderModel,
} from "./catalog";
import { AddService, type NewProvider } from "./AddService";
import {
  FORMATS,
  KINDS,
  Logo,
  PATHS,
  addressParts,
  joinAddress,
  keyLabels,
  serviceName,
} from "./provider-parts";
import { SettingsPane } from "./pane";
import { FormDialog, askRemove, newId } from "./shared";

const CAPS = [
  ["tools", "function_calling"],
  ["vision", "vision"],
  ["reasoning", "thinking"],
] as const;

const nameOfProvider = (p: Provider) => p.name || serviceName(p.service);
const hostOf = (url: string) => {
  try {
    return new URL(url).host;
  } catch {
    return "";
  }
};

const change = (key: string, next: (p: Provider) => Partial<Provider>) =>
  providers.set((list) =>
    list.map((p) => (p.key === key ? { ...p, ...next(p) } : p)),
  );

export default function Cloud() {
  useLocale();
  const pane = useContext(SettingsPane);
  const list = useLocalStore(providers);
  const [chosen, setChosen] = useState<string | null>(null);
  // where there is room for one column only: the page stands in place of the list
  const [opened, setOpened] = useState(false);
  const [adding, setAdding] = useState(false);
  const [query, setQuery] = useState("");
  const current = list.find((p) => p.key === chosen) ?? list[0];
  const q = query.trim().toLowerCase();
  const shown = list.filter(
    (p) =>
      !q ||
      `${nameOfProvider(p)} ${p.service} ${p.url}`.toLowerCase().includes(q),
  );
  const open = (key: string) => {
    setChosen(key);
    setOpened(true);
  };
  const add = ({ service, name, url, format }: NewProvider) => {
    const x = serviceOf(service);
    const same = list.filter((p) => p.service === service).length;
    const key = newId();
    providers.set((now) => [
      ...now,
      {
        key,
        service,
        name: name || (same && x.name ? `${x.name} ${same + 1}` : x.name),
        url,
        format,
        models: [],
      },
    ]);
    setAdding(false);
    setQuery("");
    open(key);
  };
  // ⌘K adds a service while this page is shown, ahead of the console's own palette
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.key.toLowerCase() !== "k") return;
      e.preventDefault();
      e.stopImmediatePropagation();
      setAdding(true);
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, []);
  if (!pane) return null;
  return createPortal(
    <div
      id="settings-cloud"
      data-testid="settings-cloud"
      className="@container/cloud flex h-full min-h-0"
    >
      <aside
        className={`${opened ? "hidden @2xl/cloud:flex" : "flex"} min-h-0 w-full shrink-0 flex-col gap-3 py-4 @2xl/cloud:w-60 @2xl/cloud:border-r @2xl/cloud:border-hairline`}
      >
        <div className="flex items-center gap-2 pl-4 pr-14 @2xl/cloud:pr-3">
          <h2 className="m-0 min-w-0 flex-1 truncate text-base font-semibold">
            {t("work.settings.cloud.title")}
          </h2>
          <IconButton
            size="sm"
            label={t("work.settings.cloud.add")}
            icon={<Plus />}
            onClick={() => setAdding(true)}
          />
        </div>
        <div className="px-3">
          <SearchInput
            size="sm"
            value={query}
            onChange={setQuery}
            placeholder={t("providers.cloud.search")}
            clearLabel={t("providers.general.clearSearch")}
          />
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-3">
          {!shown.length && (
            <StateMessage size="panel" title={t("providers.noMatch")} />
          )}
          {KINDS.map((kind) => {
            const rows = shown.filter(
              (p) => serviceOf(p.service).kind === kind,
            );
            if (!rows.length) return null;
            return (
              <div key={kind} className="pb-1">
                <div className="px-2 pt-1">
                  <GroupLabel
                    // i18n-keys: providers.cloud.kind.
                    title={tr(`providers.cloud.kind.${kind}`)}
                  />
                </div>
                <ul className="m-0 flex list-none flex-col gap-0.5 p-0">
                  {rows.map((p) => (
                    <li key={p.key}>
                      <ListItem
                        data-lines="2"
                        selected={p.key === current?.key}
                        onClick={() => open(p.key)}
                      >
                        <Logo id={p.service} size={20} />
                        <span className="flex min-w-0 flex-1 flex-col">
                          <span className="truncate text-ui font-medium">
                            {nameOfProvider(p)}
                          </span>
                          <span className="truncate text-2xs text-muted-foreground">
                            {(kind === "self" && hostOf(p.url)) ||
                              t("providers.cloud.off")}
                          </span>
                        </span>
                        <StatusIndicator status="offline" />
                      </ListItem>
                    </li>
                  ))}
                </ul>
              </div>
            );
          })}
        </div>
        <div className="px-3">
          <Button
            variant="secondary"
            size="sm"
            className="w-full justify-start"
            onClick={() => setAdding(true)}
          >
            <Plus size={14} />
            <span className="min-w-0 flex-1 truncate text-left">
              {t("work.settings.cloud.add")}
            </span>
            <Kbd>⌘K</Kbd>
          </Button>
        </div>
      </aside>
      <div
        className={`${opened ? "block" : "hidden @2xl/cloud:block"} min-h-0 min-w-0 flex-1 overflow-y-auto`}
      >
        {!current && (
          <StateMessage
            size="panel"
            title={t("work.settings.cloud.title")}
            description={t("work.settings.cloud.description")}
          />
        )}
        {current && (
          <Page
            key={current.key}
            p={current}
            back={() => setOpened(false)}
            removed={() => {
              setChosen(null);
              setOpened(false);
            }}
          />
        )}
      </div>
      {adding && (
        <AddService list={list} onClose={() => setAdding(false)} onAdd={add} />
      )}
    </div>,
    pane,
  );
}

/** A setting's control: the row's right side, or its own line where the page is narrow. */
const Control = ({ children }: { children: ReactNode }) => (
  <div className="flex w-full min-w-0 flex-col gap-1.5 @sm:w-[min(420px,60cqi)]">
    {children}
  </div>
);
const Note = ({
  children,
  tone = "text-muted-foreground",
}: {
  children: ReactNode;
  tone?: string;
}) => <p className={`m-0 text-xs break-words ${tone}`}>{children}</p>;

/** The address as it will be asked, or why it was not kept. */
const UrlResult = ({ url, format }: { url: string; format: string }) =>
  safeAddress(url) === null ? (
    <Note tone="text-error">{t("providers.cloud.urlBad")}</Note>
  ) : url.trim() ? (
    <Note>
      <span className="font-mono text-2xs break-all">
        → {url.trim().replace(/\/+$/, "") + PATHS[format]}
      </span>
    </Note>
  ) : null;

/** A key is typed, asked to be verified and forgotten: nothing stores or sends it. */
function Key({ p }: { p: Provider }) {
  const service = serviceOf(p.service);
  const [secret, setSecret] = useState("");
  const verify = () => {
    setSecret("");
    notYet();
  };
  return (
    <>
      <div className="flex items-center gap-2">
        <div className="min-w-0 flex-1">
          <PasswordInput
            aria-label={t("providers.cloud.key")}
            placeholder={
              service.kind === "self"
                ? t("providers.cloud.keyOptional")
                : t("providers.cloud.keyPaste")
            }
            value={secret}
            autoComplete="off"
            spellCheck={false}
            data-1p-ignore
            data-lpignore="true"
            labels={keyLabels()}
            onChange={(e) => {
              const native = e.nativeEvent as InputEvent;
              // a pasted key is verified right away
              if (
                native.inputType === "insertFromPaste" &&
                e.target.value.trim().length > 8
              )
                verify();
              else setSecret(e.target.value);
            }}
            onKeyDown={(e) =>
              e.key === "Enter" &&
              !e.nativeEvent.isComposing &&
              secret.trim() &&
              verify()
            }
          />
        </div>
        <Button
          variant="secondary"
          size="sm"
          onClick={() => secret.trim() && verify()}
        >
          {t("providers.cloud.verify")}
        </Button>
      </div>
      <Note>{t("providers.cloud.keyWhere")}</Note>
      {service.keyPage && (
        <div>
          <Button variant="link" size="xs" asChild>
            <a href={service.keyPage} target="_blank" rel="noreferrer">
              {t("providers.cloud.keyGet")}
              <ArrowUpRight size={12} />
            </a>
          </Button>
        </div>
      )}
    </>
  );
}

/** A server of one's own: where it is, its host and port, and a key if it asks for one. */
function SelfRows({ p }: { p: Provider }) {
  const start = addressParts(p.url);
  const [host, setHost] = useState(start.host);
  const [port, setPort] = useState(start.port);
  const [place, setPlace] = useState(
    ["127.0.0.1", "localhost", "[::1]"].includes(start.host) ? "local" : "lan",
  );
  const url = joinAddress(p.url, host, port);
  const commit = (next = url) => {
    const safe = safeAddress(next);
    if (safe !== null) change(p.key, () => ({ url: safe }));
  };
  return (
    <>
      <SettingRow
        title={t("providers.cloud.location")}
        control={
          <Segmented
            aria-label={t("providers.cloud.location")}
            value={place}
            options={[
              { value: "local", label: t("providers.general.thisMac") },
              { value: "lan", label: t("providers.cloud.lan") },
            ]}
            onChange={(next) => {
              setPlace(next);
              const at = next === "local" ? "127.0.0.1" : "";
              setHost(at);
              commit(joinAddress(p.url, at, port));
            }}
          />
        }
      />
      <SettingRow
        title={t("providers.cloud.host")}
        stack
        control={
          <Control>
            <div className="flex items-start gap-2">
              <div className="min-w-0 flex-1">
                <Input
                  className="font-mono"
                  aria-label={t("providers.cloud.host")}
                  value={host}
                  readOnly={place === "local"}
                  spellCheck={false}
                  autoComplete="off"
                  onChange={(e) => setHost(e.target.value)}
                  onBlur={() => commit()}
                  onKeyDown={(e) => e.key === "Enter" && commit()}
                />
              </div>
              <div className="w-24 shrink-0">
                <Input
                  className="font-mono"
                  aria-label={t("providers.cloud.port")}
                  value={port}
                  inputMode="numeric"
                  onChange={(e) => setPort(e.target.value)}
                  onBlur={() => commit()}
                  onKeyDown={(e) => e.key === "Enter" && commit()}
                />
              </div>
            </div>
            <UrlResult url={url} format={p.format} />
          </Control>
        }
      />
      <SettingRow
        title={t("providers.cloud.key")}
        stack
        control={
          <Control>
            <Key p={p} />
          </Control>
        }
      />
    </>
  );
}

function ServiceRows({ p }: { p: Provider }) {
  const [address, setAddress] = useState(p.url);
  const commit = () => {
    const url = safeAddress(address);
    if (url !== null) change(p.key, () => ({ url }));
  };
  return (
    <>
      <SettingRow
        title={t("providers.cloud.format")}
        stack
        control={
          <Control>
            <Picker
              aria-label={t("providers.cloud.format")}
              value={p.format}
              searchable={false}
              options={FORMATS.map((id) => ({
                value: id,
                // i18n-keys: providers.cloud.format.
                label: tr(`providers.cloud.format.${id}`),
              }))}
              onChange={(format: string) => change(p.key, () => ({ format }))}
            />
          </Control>
        }
      />
      <SettingRow
        title={t("providers.cloud.url")}
        stack
        control={
          <Control>
            <Input
              className="font-mono"
              aria-label={t("providers.cloud.url")}
              aria-invalid={safeAddress(address) === null || undefined}
              value={address}
              placeholder="https://example.com/v1"
              spellCheck={false}
              autoComplete="off"
              onChange={(e) => setAddress(e.target.value)}
              onBlur={commit}
              onKeyDown={(e) => e.key === "Enter" && commit()}
            />
            <UrlResult url={address} format={p.format} />
          </Control>
        }
      />
      <SettingRow
        title={t("providers.cloud.key")}
        stack
        control={
          <Control>
            <Key p={p} />
          </Control>
        }
      />
    </>
  );
}

function Page({
  p,
  back,
  removed,
}: {
  p: Provider;
  back: () => void;
  removed: () => void;
}) {
  const self = serviceOf(p.service).kind === "self" && p.service !== "custom";
  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-4 px-4 py-4 @2xl/cloud:px-6">
      <div className="-mb-2 @2xl/cloud:hidden">
        <Button variant="ghost" size="sm" className="-ml-3" onClick={back}>
          <ArrowLeft size={14} />
          {t("providers.cloud.back")}
        </Button>
      </div>
      {/* the window's close button stands in the corner: the heading keeps clear of it */}
      <header className="flex flex-wrap items-center gap-x-3 gap-y-2 pr-10">
        <Logo id={p.service} size={40} />
        <div className="min-w-0 flex-1 basis-40">
          <h1 className="m-0 truncate text-base font-semibold">
            {nameOfProvider(p)}
          </h1>
          <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <StatusIndicator status="offline" />
            {t("providers.cloud.off")}
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <Button variant="secondary" size="sm" onClick={notYet}>
            <RefreshCw size={14} />
            {t("providers.cloud.refresh")}
          </Button>
          <Button variant="secondary" size="sm" onClick={notYet}>
            {t("providers.cloud.test")}
          </Button>
        </div>
      </header>
      <div className="@container">
        <SettingsGroup>
          {self ? <SelfRows p={p} /> : <ServiceRows p={p} />}
        </SettingsGroup>
      </div>
      <Models p={p} />
      <Advanced p={p} removed={removed} />
    </div>
  );
}

/** The capabilities a model is marked with, as YunUI's badges in the console's words. */
function Caps({ caps }: { caps: string[] }) {
  const words: Record<string, string> = {
    functionCalling: t("providers.cloud.cap.tools"),
    vision: t("providers.cloud.cap.vision"),
    thinking: t("providers.cloud.cap.reasoning"),
  };
  return (
    <YunUIProvider adapters={{ useT: () => (key) => words[key] ?? key }}>
      {CAPS.filter(([id]) => caps.includes(id)).map(([id, capability]) => (
        <CapabilityBadge key={id} capability={capability} />
      ))}
    </YunUIProvider>
  );
}

function Models({ p }: { p: Provider }) {
  const [filter, setFilter] = useState<"all" | "on">("all");
  const [query, setQuery] = useState("");
  const [adding, setAdding] = useState(false);
  const [id, setId] = useState("");
  const q = query.trim().toLowerCase();
  const rows = p.models.filter(
    (m) => (filter === "all" || m.on) && m.id.toLowerCase().includes(q),
  );
  const set = (model: string, next: Partial<ProviderModel>) =>
    change(p.key, (x) => ({
      models: x.models.map((m) => (m.id === model ? { ...m, ...next } : m)),
    }));
  const enabled = rows.filter((m) => m.on).length;
  const all =
    enabled === 0 ? false : enabled === rows.length ? true : "indeterminate";
  const trimmed = id.trim();
  const close = () => {
    setAdding(false);
    setId("");
  };
  const context = (m: ProviderModel) =>
    m.context ? m.context.toLocaleString("en") : "—";
  return (
    <div className="@container">
      <SettingsGroup title={t("providers.cloud.models")}>
        <div className="flex flex-wrap items-center gap-2 py-3">
          <Segmented<"all" | "on">
            aria-label={t("providers.cloud.models")}
            value={filter}
            options={[
              {
                value: "all",
                label: `${t("providers.cloud.all")} ${p.models.length}`,
              },
              {
                value: "on",
                label: `${t("providers.cloud.enabled")} ${p.models.filter((m) => m.on).length}`,
              },
            ]}
            onChange={setFilter}
          />
          <span className="flex-1" />
          <div className="w-44 max-w-full">
            <SearchInput
              size="sm"
              value={query}
              onChange={setQuery}
              placeholder={t("providers.cloud.searchModels")}
              clearLabel={t("providers.general.clearSearch")}
            />
          </div>
          <Button variant="secondary" size="sm" onClick={notYet}>
            <RefreshCw size={14} />
            {t("providers.cloud.sync")}
          </Button>
          <Button variant="ghost" size="sm" onClick={() => setAdding(true)}>
            <Plus size={14} />
            {t("providers.cloud.addModel")}
          </Button>
        </div>
        {rows.length > 0 && (
          <Table scrollLabel={t("providers.cloud.models")} className="mb-2">
            <TableHeader>
              <TableRow>
                <TableHead className="w-10">
                  <Checkbox
                    checked={all}
                    aria-label={t("providers.cloud.enableAll")}
                    title={t("providers.cloud.enableAll")}
                    onCheckedChange={() => {
                      const on = all !== true;
                      const ids = new Set(rows.map((m) => m.id));
                      change(p.key, (x) => ({
                        models: x.models.map((m) =>
                          ids.has(m.id) ? { ...m, on } : m,
                        ),
                      }));
                    }}
                  />
                </TableHead>
                <TableHead className="w-full">
                  {t("providers.cloud.col.name")}
                </TableHead>
                <TableHead className="@max-lg:hidden">
                  {t("providers.cloud.col.context")}
                </TableHead>
                <TableHead className="@max-lg:hidden">
                  {t("providers.cloud.col.caps")}
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((m) => (
                <TableRow
                  key={m.id}
                  data-state={m.on ? "selected" : undefined}
                  className="cursor-pointer"
                  onClick={() => set(m.id, { on: !m.on })}
                >
                  <TableCell onClick={(e) => e.stopPropagation()}>
                    <Checkbox
                      checked={m.on}
                      aria-label={m.id}
                      onCheckedChange={() => set(m.id, { on: !m.on })}
                    />
                  </TableCell>
                  <TableCell className="max-w-0" title={m.id}>
                    <ModelEntity
                      name={m.id}
                      icon={<LocalModelIcon id={m.id} size={28} />}
                    />
                    <span className="hidden flex-wrap items-center gap-1 pt-1 @max-lg:flex">
                      <span className="font-mono text-2xs text-muted-foreground">
                        {context(m)}
                      </span>
                      <Caps caps={m.caps} />
                    </span>
                  </TableCell>
                  <TableCell className="font-mono text-xs whitespace-nowrap @max-lg:hidden">
                    {context(m)}
                  </TableCell>
                  <TableCell className="@max-lg:hidden">
                    <span className="flex gap-1">
                      <Caps caps={m.caps} />
                    </span>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
        {!rows.length && (
          <StateMessage
            className="py-6"
            status="empty"
            title={
              p.models.length
                ? t("providers.noMatch")
                : t("providers.cloud.noModels")
            }
            description={
              p.models.length ? undefined : t("providers.cloud.noModelsHelp")
            }
            action={
              p.models.length ? undefined : (
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => setAdding(true)}
                >
                  {t("providers.cloud.addModel")}
                </Button>
              )
            }
          />
        )}
      </SettingsGroup>
      {adding && (
        <FormDialog
          title={t("providers.cloud.addModel")}
          saveLabel={t("providers.add")}
          ready={!!trimmed && !p.models.some((m) => m.id === trimmed)}
          onClose={close}
          onSave={() => {
            change(p.key, (x) => ({
              models: [...x.models, { id: trimmed, on: true, caps: [] }],
            }));
            close();
          }}
        >
          <Input
            autoFocus
            className="w-full font-mono"
            aria-label={t("providers.cloud.modelId")}
            placeholder={t("providers.cloud.modelId")}
            value={id}
            spellCheck={false}
            autoComplete="off"
            onChange={(e) => setId(e.target.value)}
          />
          <Note>{t("providers.cloud.modelIdHelp")}</Note>
        </FormDialog>
      )}
    </div>
  );
}

/** Each model's context window and capabilities, marked by hand. */
function Overrides({ p }: { p: Provider }) {
  const set = (model: string, next: Partial<ProviderModel>) =>
    change(p.key, (x) => ({
      models: x.models.map((m) => (m.id === model ? { ...m, ...next } : m)),
    }));
  return (
    <div className="flex flex-col gap-2 border-b border-hairline py-3">
      <div className="text-ui font-medium">
        {t("providers.cloud.overrides")}
      </div>
      {p.models.map((m) => (
        <Collapsible key={m.id}>
          <div className="flex flex-wrap items-center gap-2">
            <span
              className="min-w-0 flex-1 basis-40 truncate font-mono text-xs"
              title={m.id}
            >
              {m.id}
            </span>
            <div className="w-24">
              <Input
                className="font-mono"
                aria-label={`${m.id} ${t("providers.cloud.col.context")}`}
                placeholder={t("providers.cloud.col.context")}
                inputMode="numeric"
                defaultValue={m.context ?? ""}
                onBlur={(e) =>
                  set(m.id, {
                    context:
                      Number(e.target.value.replace(/\D/g, "")) || undefined,
                  })
                }
              />
            </div>
            {CAPS.map(([cap]) => {
              const on = m.caps.includes(cap);
              return (
                <Chip
                  key={cap}
                  type="button"
                  pressed={on}
                  onClick={() =>
                    set(m.id, {
                      caps: on
                        ? m.caps.filter((x) => x !== cap)
                        : [...m.caps, cap],
                    })
                  }
                >
                  {/* i18n-keys: providers.cloud.cap. */}
                  {tr(`providers.cloud.cap.${cap}`)}
                </Chip>
              );
            })}
            <CollapsibleTrigger asChild>
              <Button variant="ghost" size="sm">
                {t("providers.cloud.sampling")}
                <ChevronDown size={14} />
              </Button>
            </CollapsibleTrigger>
            <IconButton
              size="sm"
              label={t("providers.cloud.removeModel", { name: m.id })}
              icon={<X />}
              onClick={() =>
                change(p.key, (x) => ({
                  models: x.models.filter((y) => y.id !== m.id),
                }))
              }
            />
          </div>
          <CollapsibleContent>
            <div className="grid grid-cols-1 gap-3 pt-2 @md:grid-cols-3">
              {["temperature", "top_p", "max_tokens"].map((key) => (
                <label key={key} className="flex min-w-0 flex-col gap-1">
                  <span className="font-mono text-2xs text-muted-foreground">
                    {key}
                  </span>
                  <Input
                    inputMode="decimal"
                    autoComplete="off"
                    onBlur={(e) => {
                      if (!e.target.value) return;
                      e.target.value = "";
                      notYet();
                    }}
                  />
                </label>
              ))}
            </div>
          </CollapsibleContent>
        </Collapsible>
      ))}
      <Note>
        {p.models.length
          ? t("providers.cloud.modelIdHelp")
          : t("providers.cloud.noModels")}
      </Note>
    </div>
  );
}

function Advanced({ p, removed }: { p: Provider; removed: () => void }) {
  const name = nameOfProvider(p);
  const fixed = p.service === "yunxin";
  return (
    <div className="@container">
      <DisclosureCard
        title={t("providers.cloud.advanced")}
        summary={
          <>
            {t("providers.cloud.advancedSummary")}
            {p.models.length > 0 && <Badge>{p.models.length}</Badge>}
          </>
        }
      >
        <SettingRow
          title={t("providers.cloud.name")}
          stack
          control={
            <Control>
              <Input
                aria-label={t("providers.cloud.name")}
                defaultValue={p.name}
                placeholder={serviceName(p.service)}
                onBlur={(e) =>
                  change(p.key, () => ({ name: e.target.value.trim() }))
                }
              />
            </Control>
          }
        />
        <SettingRow
          title={t("providers.cloud.headers")}
          stack
          control={
            <Control>
              {/* a header may carry a key: it is not kept until there is somewhere safe for it */}
              <Textarea
                rows={2}
                className="font-mono"
                aria-label={t("providers.cloud.headers")}
                placeholder="X-Header: value" // i18n-ignore
                spellCheck={false}
                autoCapitalize="off"
                onBlur={(e) => {
                  if (!e.target.value) return;
                  e.target.value = "";
                  notYet();
                }}
              />
              <Note>{t("providers.cloud.headersHelp")}</Note>
            </Control>
          }
        />
        <Overrides p={p} />
        {!fixed && (
          <SettingRow
            divider={false}
            title={t("providers.cloud.removeService")}
            description={t("providers.cloud.removeServiceHelp")}
            control={
              <Button
                variant="destructive"
                size="sm"
                onClick={async () => {
                  if (!(await askRemove(name))) return;
                  providers.set((now) => now.filter((x) => x.key !== p.key));
                  removed();
                }}
              >
                <Trash2 size={14} />
                {t("providers.remove")}
              </Button>
            }
          />
        )}
      </DisclosureCard>
    </div>
  );
}
