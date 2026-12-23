import { useState } from "react";
import { Button, FileDropzone } from "@yuhuanowo/yunui";
import { Archive } from "lucide-react";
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
  const [previewItems, setPreviewItems] = useState<{
    added: string[];
    replaced: string[];
  }>({ added: [], replaced: [] });
  const [message, setMessage] = useState("");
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
      setMessage("");
    } catch {
      setMessage(t("settings.backup.failed"));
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
      const added: string[] = [],
        replaced: string[] = [];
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
          (existing.has(x.key) ? replaced : added).push(`${scope}: ${x.name}`);
        backups[scope] = { library, defaults };
      }
      setPreviewItems({ added, replaced });
      setCandidate(backups);
      setMessage("");
    } catch {
      setMessage(t("settings.backup.invalid"));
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
      setMessage(t("settings.backup.done"));
    } catch {
      setMessage(t("settings.backup.failed"));
    }
  }
  return (
    <SectionCard
      icon={Archive}
      title={t("settings.backup.title")}
      description={t("settings.backup.help")}
      bodyClassName="px-4 pb-4"
    >
      <div className="flex flex-wrap items-center gap-3">
        <Button variant="secondary" onClick={() => void download()}>
          {t("settings.backup.export")}
        </Button>
        <FileDropzone
          accept="application/json,.json"
          onFiles={(files) => files[0] && void preview(files[0])}
          className="w-auto min-h-0 px-3 py-2 text-sm"
        >
          {t("settings.backup.choose")}
        </FileDropzone>
      </div>
      {candidate && (
        <div className="mt-4 space-y-3 break-words text-sm">
          <p>
            {t("settings.backup.preview", {
              added: previewItems.added.length,
              replaced: previewItems.replaced.length,
            })}
          </p>
          <p>
            {t("settings.backup.added")}: {previewItems.added.join(", ") || "—"}
          </p>
          <p>
            {t("settings.backup.replaced")}:{" "}
            {previewItems.replaced.join(", ") || "—"}
          </p>
          <div className="flex gap-2">
            <Button onClick={() => void restore()}>
              {t("settings.backup.restore")}
            </Button>
            <Button variant="ghost" onClick={() => setCandidate(null)}>
              {t("settings.backup.cancel")}
            </Button>
          </div>
        </div>
      )}
      {message && (
        <p role="status" className="mt-3 text-sm">
          {message}
        </p>
      )}
    </SectionCard>
  );
}
