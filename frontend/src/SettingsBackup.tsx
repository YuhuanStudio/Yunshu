import { useState } from "react";
import { Button, FileDropzone } from "@yuhuanowo/yunui";
import { Archive } from "lucide-react";
import { t } from "./i18n/index.ts";
import { SectionCard } from "./ui";
import { readStoredLibrary, writeLibraryChanges } from "./library-store.ts";
import {
  allDefaults,
  writeDefault,
  type ModelDefault,
} from "./playground-defaults.ts";
import { parseSettings, type Library } from "./playground-library.ts";
import { downloadLibrary, parseExport } from "./playground-transfer.ts";

type Backup = { library: Library; defaults: Record<string, ModelDefault> };

export default function SettingsBackup({ baseUrl }: { baseUrl: string }) {
  const [candidate, setCandidate] = useState<Backup | null>(null);
  const [previewItems, setPreviewItems] = useState<{
    added: string[];
    replaced: string[];
  }>({ added: [], replaced: [] });
  const [message, setMessage] = useState("");
  async function stored() {
    const found = await readStoredLibrary(baseUrl);
    if (!found?.complete) throw Error();
    return found.library;
  }
  async function download() {
    try {
      downloadLibrary(await stored(), baseUrl);
      setMessage("");
    } catch {
      setMessage(t("settings.backup.failed"));
    }
  }
  async function preview(file: File) {
    setCandidate(null);
    try {
      const raw = JSON.parse(await file.text());
      const library = parseExport(raw);
      if (
        !library ||
        raw.kind !== "yunshu.playground" ||
        !Array.isArray(raw.history) ||
        !Array.isArray(raw.presets) ||
        library.history.length !== raw.history.length ||
        library.presets.length !== raw.presets.length ||
        !raw.modelDefaults ||
        typeof raw.modelDefaults !== "object" ||
        Array.isArray(raw.modelDefaults)
      )
        throw Error();
      const defaults: Record<string, ModelDefault> = {};
      for (const [model, value] of Object.entries(raw.modelDefaults)) {
        const parsed = parseSettings(value);
        if (!parsed) throw Error();
        defaults[model] = {
          temperature: parsed.temperature,
          maxTokens: parsed.maxTokens,
          ...(parsed.sampling ? { sampling: parsed.sampling } : {}),
          thinking: parsed.thinking,
        };
      }
      const current = await stored(),
        currentDefaults = allDefaults(baseUrl);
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
      setPreviewItems({
        added: incoming.filter((x) => !existing.has(x.key)).map((x) => x.name),
        replaced: incoming
          .filter((x) => existing.has(x.key))
          .map((x) => x.name),
      });
      setCandidate({ library, defaults });
      setMessage("");
    } catch {
      setMessage(t("settings.backup.invalid"));
    }
  }
  async function restore() {
    if (!candidate) return;
    try {
      const result = await writeLibraryChanges(
        baseUrl,
        {
          putHistory: candidate.library.history,
          putPresets: candidate.library.presets,
          deleteHistory: [],
          deletePresets: [],
        },
        new Map(),
      );
      if (!result) throw Error();
      for (const [model, value] of Object.entries(candidate.defaults))
        if (!writeDefault(baseUrl, model, value)) throw Error();
      if (typeof BroadcastChannel !== "undefined") {
        const channel = new BroadcastChannel(`yunshu-playground:${baseUrl}`);
        channel.postMessage("changed");
        channel.close();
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
          className="w-auto min-h-0 px-3 py-2"
        >
          {t("settings.backup.choose")}
        </FileDropzone>
      </div>
      {candidate && (
        <div className="mt-4 space-y-3">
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
