import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  Button,
  Card,
  Spinner,
  Field,
} from "@yuhuanowo/yunui";
import { Hourglass, Trash2, X } from "lucide-react";
import { ApiError, loadModel, type Connection } from "../api";
import { ModelPicker } from "../LazyModelPicker";
import { MediaGallery, type MediaResult } from "@yuhuanowo/yunui/patterns";
import { ErrorNote } from "../error-note";
import { t } from "../i18n/index.ts";
import type { Engine } from "../ui";
import {
  newId,
  studioHistory,
  type StudioEntry,
  type StudioKind,
} from "./studio-history";

/** The model kinds each section serves (engine `kind` values). */
export const KINDS: Record<string, readonly string[]> = {
  image: ["image_gen"],
  video: ["video"],
  speech: ["tts"],
  transcribe: ["asr"],
  read: ["ocr", "vlm"],
  voice: ["omni", "llm", "vlm"],
  embedding: ["embedding"],
  rerank: ["reranker"],
};

/** Models of the given kinds, loaded first; an unloaded one is loaded through the usual flow when a run needs it. */
export function useStudioModels(engine: Engine, kinds: readonly string[]) {
  const all = engine.status?.models;
  return useMemo(
    () =>
      (all ?? [])
        .filter((m) => kinds.includes(m.kind.toLowerCase()))
        .sort((a, b) => Number(b.loaded) - Number(a.loaded)),
    [all, kinds],
  );
}

/** Keeps a chosen model that still exists, else the first loaded one. */
export function useChosenModel(models: readonly { id: string; loaded: boolean }[]) {
  const [model, setModel] = useState("");
  useEffect(() => {
    if (!models.some((m) => m.id === model))
      setModel((models.find((m) => m.loaded) ?? models[0])?.id ?? "");
  }, [models, model]);
  return [model, setModel] as const;
}

/** Plain-sentence text of a failure. */
export function errText(e: unknown): string {
  if (e instanceof ApiError) return e.publicMessage;
  if (e instanceof Error) return e.message;
  return "";
}

/** Load a model that is not loaded yet; the Models page's own flow. */
export async function ensureLoaded(
  connection: Connection,
  models: readonly { id: string; loaded: boolean }[],
  id: string,
  signal?: AbortSignal,
) {
  if (models.find((m) => m.id === id)?.loaded) return;
  await loadModel(connection, id, { signal });
}

/** One cancellable run: `start(fn)` gives fn an abort signal; `cancel()` aborts it; failures become a sentence. */
export function useRun() {
  const ctl = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<{ message: string; detail?: string } | null>(null);
  const [cancelled, setCancelled] = useState(false);
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      ctl.current?.abort();
    };
  }, []);
  const start = useCallback(
    async (fn: (signal: AbortSignal) => Promise<void>, failed: string) => {
      ctl.current?.abort();
      const c = new AbortController();
      ctl.current = c;
      setBusy(true);
      setError(null);
      setCancelled(false);
      try {
        await fn(c.signal);
      } catch (e) {
        if (!mounted.current) return;
        if (c.signal.aborted) setCancelled(true);
        else
          setError({
            message: errText(e) || failed,
            detail:
              e instanceof ApiError && typeof e.detail === "string"
                ? e.detail
                : undefined,
          });
      } finally {
        if (mounted.current && ctl.current === c) setBusy(false);
      }
    },
    [],
  );
  const cancel = useCallback(() => ctl.current?.abort(), []);
  return { busy, error, cancelled, start, cancel, setError };
}

/** The kind-filtered picker; with no model of the kind it says where to get one. */
export function StudioModelField({
  models,
  value,
  onChange,
  label,
}: {
  models: readonly { id: string; kind: string; loaded: boolean; size_gb?: number }[];
  value: string;
  onChange: (id: string) => void;
  label: string;
}) {
  if (!models.length)
    return (
      <Field label={label}>
        <p className="text-sm text-muted-foreground" data-testid="studio-no-model">
          {t("studio.noModel")}{" "}
          <a className="underline" href="#/models">
            {t("studio.noModelLink")}
          </a>
        </p>
      </Field>
    );
  const picked = models.find((m) => m.id === value);
  return (
    <Field
      label={label}
      hint={picked && !picked.loaded ? t("studio.willLoad") : undefined}
    >
      <ModelPicker
        models={[...models]}
        value={value}
        onChange={onChange}
        className="w-full"
        label={label}
      />
    </Field>
  );
}

/** Two-column layout: controls left, result right; stacks below 1024 px. */
export function StudioLayout({
  controls,
  children,
}: {
  controls: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="grid gap-4 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)]">
      <Card className="space-y-4 p-4 lg:self-start">{controls}</Card>
      <div className="min-w-0 space-y-4">{children}</div>
    </div>
  );
}

/**
 * The result area. Empty or running it holds `minH`; once it has a result (`filled`) it is as tall as the result, and a new run
 * keeps the height it had, so nothing below it moves. The status and cancel row exists only while there is something to say.
 */
export function ResultSlot({
  children,
  busy,
  held = false,
  filled = false,
  status,
  onCancel,
  error,
  cancelled,
  testId,
  minH = "min-h-80",
}: {
  children: ReactNode;
  busy: boolean;
  /** The run stands still for other requests: nothing on the card may move. */
  held?: boolean;
  filled?: boolean;
  status?: ReactNode;
  onCancel?: () => void;
  error?: { message: string; detail?: string } | null;
  cancelled?: boolean;
  testId?: string;
  minH?: string;
}) {
  const card = useRef<HTMLDivElement | null>(null);
  const kept = useRef(0);
  useEffect(() => {
    if (!busy && card.current) kept.current = card.current.offsetHeight;
  });
  const header = busy || cancelled;
  return (
    <Card
      ref={card}
      className={`${filled && !busy ? "" : minH} flex flex-col gap-3 p-4`}
      style={busy && filled && kept.current ? { minHeight: kept.current } : undefined}
      data-testid={testId}
    >
      {header && (
        <div className="flex min-h-8 items-center justify-between gap-3">
          <div className="flex min-w-0 items-center gap-2 text-sm text-muted-foreground" aria-live="polite">
            {busy && (held ? <Hourglass size={16} className="shrink-0" aria-hidden /> : <Spinner />)}
            <span className="truncate">{busy ? status : t("studio.cancelled")}</span>
          </div>
          {busy && onCancel && (
            <Button size="sm" variant="outline" onClick={onCancel} data-testid="studio-cancel">
              <X className="size-4" />
              {t("studio.cancel")}
            </Button>
          )}
        </div>
      )}
      {error && <ErrorNote message={error.message} detail={error.detail} />}
      <div className="flex min-h-0 flex-1 flex-col">{children}</div>
    </Card>
  );
}

/** Entries of one kind from the browser history, newest first, with a reload on `refresh`. */
export function useStudioHistory(kind: StudioKind) {
  const [entries, setEntries] = useState<StudioEntry[]>([]);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true;
    void studioHistory()
      .list(kind)
      .then((rows) => live && setEntries(rows))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [kind, tick]);
  const refresh = useCallback(() => setTick((n) => n + 1), []);
  const add = useCallback(
    async (e: Omit<StudioEntry, "id" | "kind" | "createdAt">) => {
      const entry: StudioEntry = {
        ...e,
        id: newId(kind),
        kind,
        createdAt: Date.now(),
      };
      await studioHistory().put(entry);
      refresh();
      return entry;
    },
    [kind, refresh],
  );
  /** Rewrite one entry (a video job moving from queued to done); the list is read again. */
  const update = useCallback(
    async (entry: StudioEntry) => {
      await studioHistory().put(entry);
      refresh();
    },
    [refresh],
  );
  const remove = useCallback(
    async (id: string) => {
      await studioHistory().remove(id);
      refresh();
    },
    [refresh],
  );
  const clear = useCallback(async () => {
    await studioHistory().clear(kind);
    refresh();
  }, [kind, refresh]);
  return { entries, add, update, remove, clear, refresh };
}

/** Object URLs for the blobs of entries; revoked when the list changes. */
export function useBlobUrls(entries: readonly StudioEntry[]) {
  const [urls, setUrls] = useState<Record<string, string>>({});
  useEffect(() => {
    const next: Record<string, string> = {};
    for (const e of entries) if (e.blob) next[e.id] = URL.createObjectURL(e.blob);
    setUrls(next);
    return () => Object.values(next).forEach((u) => URL.revokeObjectURL(u));
  }, [entries]);
  return urls;
}

/** The history of media results: YunUI's MediaGallery (image, video and audio tiles), with a clear action. */
export function MediaHistory({
  kind,
  entries,
  onRemove,
  onClear,
  onPreview,
  onDownload,
  meta,
}: {
  kind: "image" | "video" | "audio";
  entries: readonly StudioEntry[];
  onRemove: (id: string) => void;
  onClear: () => void;
  onPreview?: (e: StudioEntry) => void;
  onDownload: (e: StudioEntry) => void;
  meta?: (e: StudioEntry) => ReactNode;
}) {
  const byId = new Map(entries.map((e) => [e.id, e]));
  const items: MediaResult[] = entries
    .filter((e) => e.blob)
    .map((e) => ({ id: e.id, url: "", kind, prompt: e.title, model: e.model, meta: meta?.(e) }));
  // the gallery asks for an address when a tile comes near the view; each is made once and released with the page
  const made = useRef(new Map<string, string>());
  useEffect(() => {
    const urls = made.current;
    return () => {
      urls.forEach((u) => URL.revokeObjectURL(u));
      urls.clear();
    };
  }, []);
  const loadSrc = (i: MediaResult) => {
    let url = made.current.get(i.id);
    const blob = byId.get(i.id)?.blob;
    if (!url && blob) made.current.set(i.id, (url = URL.createObjectURL(blob)));
    return url ?? "";
  };
  const pick = (f: ((e: StudioEntry) => void) | undefined) =>
    f ? (i: MediaResult) => { const e = byId.get(i.id); if (e) f(e); } : undefined;
  return (
    <div className="space-y-2" data-testid="studio-history">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-medium">{t("studio.history")}</h3>
        {entries.length > 0 && (
          <Button size="sm" variant="ghost" onClick={onClear} data-testid="studio-clear">
            <Trash2 className="size-4" />
            {t("studio.clearHistory")}
          </Button>
        )}
      </div>
      <MediaGallery
        items={items}
        loadSrc={loadSrc}
        {...(kind === "audio" ? { viewMode: "list" as const } : {})}
        onDelete={(i) => onRemove(i.id)}
        onDownload={pick(onDownload)}
        onPreview={pick(onPreview)}
        empty={<p className="py-6 text-center text-sm text-muted-foreground">{t("studio.historyEmpty")}</p>}
        labels={{
          download: t("studio.download"),
          delete: t("studio.delete"),
          gridView: t("studio.gridView"),
          listView: t("studio.listView"),
          failed: t("studio.failed"),
          processing: t("studio.working"),
          starting: t("studio.starting"),
          expired: t("studio.expired"),
        }}
      />
    </div>
  );
}

/** Base64 (no prefix) to a Blob. */
export function b64Blob(b64: string, type: string): Blob {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type });
}

export const blobToB64 = (blob: Blob) =>
  new Promise<string>((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(",")[1] ?? "");
    r.onerror = () => reject(r.error);
    r.readAsDataURL(blob);
  });

/** The history of text results (transcripts, readings): a list that reopens an entry. */
export function TextHistory({
  entries,
  onOpen,
  onRemove,
  onClear,
  activeId,
}: {
  entries: readonly StudioEntry[];
  onOpen: (e: StudioEntry) => void;
  onRemove: (id: string) => void;
  onClear: () => void;
  activeId?: string | null;
}) {
  return (
    <div className="space-y-2" data-testid="studio-history">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-medium">{t("studio.history")}</h3>
        {entries.length > 0 && (
          <Button size="sm" variant="ghost" onClick={onClear} data-testid="studio-clear">
            <Trash2 className="size-4" />
            {t("studio.clearHistory")}
          </Button>
        )}
      </div>
      {entries.length === 0 ? (
        <p className="py-6 text-center text-sm text-muted-foreground">{t("studio.historyEmpty")}</p>
      ) : (
        <ul className="divide-y divide-border rounded-lg border border-border">
          {entries.map((e) => (
            <li key={e.id} className="flex items-center gap-2 p-2" data-testid="studio-history-item">
              <Button
                variant="ghost"
                className={`h-auto min-w-0 flex-1 justify-start px-2 py-1 text-left ${activeId === e.id ? "bg-muted" : ""}`}
                onClick={() => onOpen(e)}
              >
                <span className="min-w-0">
                  <span className="block truncate text-sm">{e.title}</span>
                  <span className="block truncate text-xs text-muted-foreground">
                    {e.model} · {new Date(e.createdAt).toLocaleString()}
                  </span>
                </span>
              </Button>
              <Button size="icon" className="shrink-0" variant="ghost" aria-label={t("studio.delete")} onClick={() => onRemove(e.id)}>
                <Trash2 className="size-4" />
              </Button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

