import { dropLabels } from "./drop-labels.ts";
import { useState } from "react";
import {
  Alert,
  Button,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  FileDropzone,
} from "@yuhuanowo/yunui";
import { SettingRow } from "@yuhuanowo/yunui/patterns";
import { Archive, Download, Upload } from "lucide-react";
import { t } from "./i18n/index.ts";
import { SectionCard } from "./ui";
import {
  readStoredLibrary,
  storedLibraryScopes,
  writeLibraryChanges,
} from "./library-store.ts";
import {
  allDefaults,
  writeDefault,
  type ModelDefault,
} from "./playground-defaults.ts";
import {
  parseSettings,
  parseLibrary,
  libraryKey,
  type Library,
} from "./playground-library.ts";
import {
  exportLibrary,
  mergeLibraries,
  parseExport,
} from "./playground-transfer.ts";
import { saveBlob } from "./save-blob.ts";

type Backup = { library: Library; defaults: Record<string, ModelDefault> };
type Backups = Record<string, Backup>;

export default function SettingsBackup({ baseUrl }: { baseUrl: string }) {
  const [candidate, setCandidate] = useState<Backups | null>(null);
  const [items, setItems] = useState<
    { scope: string; name: string; replaced: boolean }[]
  >([]);
  const [message, setMessage] = useState<{ error: boolean; text: string }>();
  const failed = (text: string) => setMessage({ error: true, text });
  async function stored(scope: string) {
    const found = await readStoredLibrary(scope);
    if (!found?.complete) throw Error();
    const legacy = parseLibrary(localStorage.getItem(libraryKey(scope)));
    const history = new Map(legacy.history.map((item) => [item.id, item]));
    for (const item of found.library.history) {
      const previous = history.get(item.id);
      if (!previous || item.at >= previous.at) history.set(item.id, item);
    }
    const presets = new Map(legacy.presets.map((item) => [item.id, item]));
    for (const item of found.library.presets) presets.set(item.id, item);
    return { history: [...history.values()], presets: [...presets.values()] };
  }
  function validScope(scope: string) {
    try {
      const url = new URL(scope);
      return (
        ["http:", "https:"].includes(url.protocol) &&
        !url.username &&
        !url.password &&
        !url.search &&
        !url.hash
      );
    } catch {
      return false;
    }
  }
  async function download() {
    try {
      const scopes = new Set(await storedLibraryScopes());
      const prefixes = [
        "yunshu.console.playground:",
        "yunshu.console.playground.defaults:",
      ];
      for (let i = 0; i < localStorage.length; i++) {
        const key = localStorage.key(i) ?? "";
        for (const prefix of prefixes)
          if (key.startsWith(prefix)) {
            const scope = key.slice(prefix.length);
            if (validScope(scope)) scopes.add(scope);
          }
      }
      scopes.add(baseUrl);
      const services = await Promise.all(
        [...scopes].map(async (scope) => ({
          scope,
          ...exportLibrary(await stored(scope)),
          modelDefaults: allDefaults(scope),
        })),
      );
      saveBlob(
        "yunshu-backup.json",
        new Blob(
          [
            JSON.stringify(
              { kind: "yunshu.backup", schema: 1, services },
              null,
              2,
            ),
          ],
          { type: "application/json" },
        ),
      );
      setMessage(undefined);
    } catch {
      failed(t("settings.backup.failed"));
    }
  }
  async function preview(file: File) {
    setCandidate(null);
    try {
      const raw = JSON.parse(await file.text());
      const services =
        raw.kind === "yunshu.backup" &&
        raw.schema === 1 &&
        Array.isArray(raw.services)
          ? raw.services
          : raw.kind === "yunshu.playground"
            ? [{ ...raw, scope: baseUrl }]
            : null;
      if (!services) throw Error();
      const backups: Backups = Object.create(null);
      const found: typeof items = [];
      for (const service of services) {
        const scope = service.scope;
        if (
          typeof scope !== "string" ||
          !validScope(scope) ||
          Object.hasOwn(backups, scope)
        )
          throw Error();
        const library = parseExport(service);
        if (
          !library ||
          !Array.isArray(service.history) ||
          !Array.isArray(service.presets) ||
          library.history.length !== service.history.length ||
          library.presets.length !== service.presets.length ||
          !service.modelDefaults ||
          typeof service.modelDefaults !== "object" ||
          Array.isArray(service.modelDefaults)
        )
          throw Error();
        const defaults: Record<string, ModelDefault> = Object.create(null);
        for (const [model, value] of Object.entries(service.modelDefaults)) {
          const parsed = parseSettings(value);
          if (!parsed) throw Error();
          defaults[model] = {
            temperature: parsed.temperature,
            maxTokens: parsed.maxTokens,
            ...(parsed.sampling ? { sampling: parsed.sampling } : {}),
            thinking: parsed.thinking,
          };
        }
        const current = await stored(scope),
          currentDefaults = allDefaults(scope);
        const existing = new Set([
          ...current.history.map((x) => `h:${x.id}`),
          ...current.presets.map((x) => `p:${x.id}`),
          ...Object.keys(currentDefaults).map((x) => `d:${x}`),
        ]);
        const incoming = [
          ...library.history.map((x) => ({ key: `h:${x.id}`, name: x.title })),
          ...library.presets.map((x) => ({ key: `p:${x.id}`, name: x.name })),
          ...Object.keys(defaults).map((x) => ({ key: `d:${x}`, name: x })),
        ];
        if (new Set(incoming.map((x) => x.key)).size !== incoming.length)
          throw Error();
        for (const x of incoming)
          found.push({ scope, name: x.name, replaced: existing.has(x.key) });
        backups[scope] = { library, defaults };
      }
      setItems(found);
      setCandidate(backups);
      setMessage(undefined);
    } catch {
      failed(t("settings.backup.invalid"));
    }
  }
  async function restore() {
    if (!candidate) return;
    try {
      for (const [scope, backup] of Object.entries(candidate)) {
        // Move legacy localStorage records before applying the backup, so they cannot
        // later resurrect an older preset or displace a restored conversation.
        const legacyKey = libraryKey(scope);
        const legacyRaw = localStorage.getItem(legacyKey);
        const current = await stored(scope);
        const disk = await readStoredLibrary(scope);
        if (!disk?.complete) throw Error();
        const diskHistory = new Map(
          disk.library.history.map((item) => [item.id, item]),
        );
        const diskPresets = new Set(
          disk.library.presets.map((item) => item.id),
        );
        const histories = new Map(
          current.history
            .filter(
              (item) =>
                !diskHistory.has(item.id) ||
                item.at > diskHistory.get(item.id)!.at,
            )
            .map((item) => [item.id, item]),
        );
        const presets = new Map(
          current.presets
            .filter((item) => !diskPresets.has(item.id))
            .map((item) => [item.id, item]),
        );
        for (const item of backup.library.history) histories.set(item.id, item);
        for (const item of backup.library.presets) presets.set(item.id, item);
        const result = await writeLibraryChanges(
          scope,
          {
            putHistory: [...histories.values()],
            putPresets: [...presets.values()],
            deleteHistory: [],
            deletePresets: [],
          },
          new Map(),
        );
        if (!result) throw Error();
        if (localStorage.getItem(legacyKey) === legacyRaw)
          localStorage.removeItem(legacyKey);
        for (const [model, value] of Object.entries(backup.defaults))
          if (!writeDefault(scope, model, value)) throw Error();
        if (typeof BroadcastChannel !== "undefined") {
          const channel = new BroadcastChannel(`yunshu-playground:${scope}`);
          channel.postMessage("changed");
          channel.close();
        }
      }
      setCandidate(null);
      setMessage({ error: false, text: t("settings.backup.done") });
    } catch {
      failed(t("settings.backup.failed"));
    }
  }
  const replaced = items.filter((x) => x.replaced).length,
    services = new Set(items.map((x) => x.scope)).size;
  return (
    <SectionCard
      icon={Archive}
      title={t("settings.backup.title")}
      description={t("settings.backup.help")}
      bodyClassName="px-4 pb-1"
    >
      <SettingRow
        divider={false}
        title={t("settings.backup.export")}
        description={t("settings.backup.exportHelp")}
        control={
          <Button size="sm" variant="secondary" onClick={() => void download()}>
            <Download size={13} />
            {t("settings.backup.exportAction")}
          </Button>
        }
      />
      <SettingRow
        divider={false}
        title={t("settings.backup.restoreTitle")}
        description={t("settings.backup.restoreHelp")}
        control={
          <FileDropzone
            labels={dropLabels()}
            accept="application/json,.json"
            onFiles={(files) => files[0] && void preview(files[0])}
            className="btn btn-secondary btn-sm h-[34px] w-fit flex-row gap-1.5 border border-solid px-3 py-0"
          >
            <Upload size={13} />
            {t("settings.backup.choose")}
          </FileDropzone>
        }
      />
      {message && (
        <Alert
          className="mb-3 mt-1"
          variant={message.error ? "error" : "success"}
        >
          {message.text}
        </Alert>
      )}
      <Dialog open={!!candidate} onOpenChange={(o) => !o && setCandidate(null)}>
        <DialogContent className="max-w-lg" data-testid="backup-preview">
          <DialogTitle>{t("settings.backup.confirmTitle")}</DialogTitle>
          <DialogDescription>
            {t("settings.backup.preview", {
              added: items.length - replaced,
              replaced,
            })}
          </DialogDescription>
          <ul className="mt-4 max-h-72 divide-y divide-border overflow-y-auto text-sm">
            {items.map((x, i) => (
              <li key={i} className="flex items-baseline gap-4 py-2">
                <span className="min-w-0 flex-1">
                  <span className="block truncate" title={x.name}>
                    {x.name || t("settings.backup.untitled")}
                  </span>
                  {services > 1 && (
                    <span className="block truncate text-xs text-muted-foreground">
                      {x.scope}
                    </span>
                  )}
                </span>
                <span className="shrink-0 text-xs text-muted-foreground">
                  {t(
                    x.replaced
                      ? "settings.backup.replaced"
                      : "settings.backup.added",
                  )}
                </span>
              </li>
            ))}
          </ul>
          <div className="mt-4 flex justify-end gap-2">
            <Button
              size="sm"
              variant="ghost"
              onClick={() => setCandidate(null)}
            >
              {t("settings.backup.cancel")}
            </Button>
            <Button size="sm" onClick={() => void restore()}>
              {t("settings.backup.restore")}
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </SectionCard>
  );
}
