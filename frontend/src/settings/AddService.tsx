import { useLayoutEffect, useRef, useState } from "react";
import {
  Button,
  CommandPalette,
  Field,
  Input,
  Kbd,
  PasswordInput,
  Picker,
  Segmented,
} from "@yuhuanowo/yunui";
import { ArrowUpRight } from "lucide-react";
import { t, tr, useLocale } from "../i18n/index.ts";
import { notYet } from "../not-yet.ts";
import {
  SERVICES,
  safeAddress,
  serviceOf,
  type Format,
  type Provider,
} from "./catalog";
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
import { FormDialog } from "./shared";

export interface NewProvider {
  service: string;
  name: string;
  url: string;
  format: string;
}

/** What to add is picked from a command palette, then confirmed in a small form. */
export function AddService({
  list,
  onClose,
  onAdd,
}: {
  list: Provider[];
  onClose: () => void;
  onAdd: (next: NewProvider) => void;
}) {
  useLocale();
  const [picked, setPicked] = useState<string | null>(null);
  if (picked)
    return (
      <AddForm
        id={picked}
        onBack={() => setPicked(null)}
        onClose={onClose}
        onAdd={onAdd}
      />
    );
  return <Palette list={list} onClose={onClose} onPick={setPicked} />;
}

/** YunUI's palette is drawn on the body, outside the settings window: that window's Dialog would take the focus back
 *  from it and count a press on it as a press outside itself. While the palette is open neither is passed on. */
function useOverDialog() {
  useLayoutEffect(() => {
    const mine = (node: unknown) =>
      node instanceof Element &&
      !!node.closest("body > [role=dialog][aria-modal=true][data-state]");
    const hold = (e: Event) => {
      if (mine(e.target) || mine((e as FocusEvent).relatedTarget))
        e.stopImmediatePropagation();
    };
    const types = ["focusin", "focusout", "pointerdown"];
    types.forEach((type) => window.addEventListener(type, hold, true));
    // the dialog also turns presses off for the whole body
    const frame = requestAnimationFrame(() => {
      for (const node of document.querySelectorAll<HTMLElement>(
        "body > [role=dialog][aria-modal=true][data-state]",
      )) {
        node.style.pointerEvents = "auto";
        node.querySelector("input")?.focus();
      }
    });
    return () => {
      cancelAnimationFrame(frame);
      types.forEach((type) => window.removeEventListener(type, hold, true));
    };
  }, []);
}

function Palette({
  list,
  onClose,
  onPick,
}: {
  list: Provider[];
  onClose: () => void;
  onPick: (id: string) => void;
}) {
  useOverDialog();
  const [query, setQuery] = useState("");
  // the palette closes itself after a choice: that one is not the reader's close
  const chose = useRef(false);
  const q = query.trim().toLowerCase();
  const found = SERVICES.filter(
    (x) =>
      !q || `${serviceName(x.id)} ${x.id} ${x.url}`.toLowerCase().includes(q),
  );
  const items = KINDS.flatMap((kind) =>
    found
      .filter((x) => x.kind === kind)
      .map((x) => {
        const added = list.filter((p) => p.service === x.id).length;
        const port = x.kind === "self" ? addressParts(x.url).port : "";
        const meta = added
          ? t("providers.cloud.added", { n: added })
          : port && `:${port}`;
        return {
          id: x.id,
          // i18n-keys: providers.cloud.kind.
          group: tr(`providers.cloud.kind.${kind}`),
          title: (
            <span className="flex items-center gap-2">
              <span className="min-w-0 flex-1 truncate">
                {serviceName(x.id)}
              </span>
              {meta && (
                <span
                  className={`shrink-0 text-2xs ${added ? "text-success" : "text-muted-foreground"}`}
                >
                  {meta}
                </span>
              )}
            </span>
          ),
          description:
            x.id === "yunxin"
              ? t("work.settings.cloud.yunxin")
              : x.id === "custom"
                ? t("work.settings.cloud.customHelp")
                : undefined,
          icon: <Logo id={x.id} size={16} />,
          onSelect: () => {
            chose.current = true;
            onPick(x.id);
          },
        };
      }),
  );
  const legend = [
    ["↑↓", t("providers.cloud.keyMove")],
    ["↵", t("providers.cloud.keyNext")],
    ["esc", t("settings.admin.dismiss")],
  ] as const;
  return (
    <CommandPalette
      open
      onClose={() => {
        if (chose.current) chose.current = false;
        else onClose();
      }}
      query={query}
      onQueryChange={setQuery}
      items={items}
      empty={t("providers.noMatch")}
      footer={
        <span className="flex items-center gap-3.5">
          {legend.map(([key, label]) => (
            <span key={key} className="flex items-center gap-1.5">
              <Kbd>{key}</Kbd>
              {label}
            </span>
          ))}
        </span>
      }
      labels={{
        placeholder: t("providers.cloud.searchServices"),
        title: t("work.settings.cloud.add"),
        close: t("settings.admin.dismiss"),
      }}
    />
  );
}

function AddForm({
  id,
  onBack,
  onClose,
  onAdd,
}: {
  id: string;
  onBack: () => void;
  onClose: () => void;
  onAdd: (next: NewProvider) => void;
}) {
  const service = serviceOf(id);
  const self = service.kind === "self" && id !== "custom";
  const start = addressParts(service.url);
  const [place, setPlace] = useState("local");
  const [host, setHost] = useState(start.host);
  const [port, setPort] = useState(start.port);
  const [url, setUrl] = useState(service.url);
  const [format, setFormat] = useState<Format>(service.format);
  const [name, setName] = useState("");
  // only ever held while the form is open: nothing stores or sends it
  const [secret, setSecret] = useState("");
  const address = self ? joinAddress(service.url, host, port) : url;
  const safe = safeAddress(address);
  const fallback = serviceName(id);
  return (
    <FormDialog
      logo={<Logo id={id} size={20} />}
      title={t("providers.cloud.addTitle", { name: fallback })}
      // i18n-keys: providers.cloud.format.
      sub={tr(`providers.cloud.format.${format}`)}
      footnote={self ? undefined : t("providers.cloud.keyWhere")}
      saveLabel={t("providers.add")}
      lead={
        self ? (
          <Button type="button" variant="secondary" size="sm" onClick={notYet}>
            {t("providers.cloud.testConnection")}
          </Button>
        ) : undefined
      }
      onClose={onClose}
      onEscape={onBack}
      onSave={() => {
        if (safe === null) return t("providers.cloud.urlBad");
        onAdd({ service: id, name: name.trim(), url: safe, format });
        if (secret) notYet();
      }}
    >
      {self && (
        <>
          <Segmented
            aria-label={t("providers.cloud.location")}
            value={place}
            options={[
              { value: "local", label: t("providers.general.thisMac") },
              { value: "lan", label: t("providers.cloud.lan") },
            ]}
            onChange={(next) => {
              setPlace(next);
              setHost(next === "local" ? "127.0.0.1" : "");
            }}
          />
          <div className="flex items-end gap-2">
            <Field className="min-w-0 flex-1" label={t("providers.cloud.host")}>
              <Input
                className="font-mono"
                value={host}
                readOnly={place === "local"}
                spellCheck={false}
                autoComplete="off"
                onChange={(e) => setHost(e.target.value)}
              />
            </Field>
            <Field className="w-24" label={t("providers.cloud.port")}>
              <Input
                className="font-mono"
                value={port}
                inputMode="numeric"
                onChange={(e) => setPort(e.target.value)}
              />
            </Field>
          </div>
        </>
      )}
      {id === "custom" && (
        <>
          <Field label={t("providers.cloud.format")}>
            <Picker
              aria-label={t("providers.cloud.format")}
              value={format}
              searchable={false}
              options={FORMATS.map((f) => ({
                value: f,
                label: tr(`providers.cloud.format.${f}`),
              }))}
              onChange={(f) => setFormat(f as Format)}
            />
          </Field>
          <Field label={t("providers.cloud.url")}>
            <Input
              autoFocus
              className="font-mono"
              value={url}
              placeholder="https://example.com/v1"
              spellCheck={false}
              autoComplete="off"
              onChange={(e) => setUrl(e.target.value)}
            />
          </Field>
        </>
      )}
      {!self && (
        <Field label={t("providers.cloud.key")}>
          <PasswordInput
            autoFocus={id !== "custom"}
            value={secret}
            placeholder={t("providers.cloud.keyPaste")}
            autoComplete="off"
            spellCheck={false}
            data-1p-ignore
            data-lpignore="true"
            labels={keyLabels()}
            onChange={(e) => setSecret(e.target.value)}
          />
        </Field>
      )}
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
      <Field label={t("providers.cloud.name")}>
        <Input
          value={name}
          placeholder={fallback}
          spellCheck={false}
          onChange={(e) => setName(e.target.value)}
        />
      </Field>
      {safe && (
        <p className="m-0 font-mono text-2xs break-all text-muted-foreground">
          → {safe + PATHS[format]}
        </p>
      )}
    </FormDialog>
  );
}
