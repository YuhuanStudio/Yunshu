import { serverMessage } from "../admin-key.ts";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  Button,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  Field,
  IconButton,
  NumberInput,
  StateMessage,
} from "@yuhuanowo/yunui";
import {
  Dices,
  FolderOpen,
  History,
  Hourglass,
  SlidersHorizontal,
  Trash2,
  X,
} from "lucide-react";
import { ApiError, loadModel, type Connection } from "../api";
import { ModelPicker } from "../LazyModelPicker";
import {
  GenerationWorkspace,
  MediaEmptyState,
  MediaGallery,
  ResultStage,
  type MediaResult,
} from "@yuhuanowo/yunui/patterns";
import { getLocale, t } from "../i18n/index.ts";
import type { Engine } from "../ui";
import { serving, useModelCards, type Role } from "../model-takes.ts";
import { sayGone } from "../default-gone.ts";
import { modelFor, type Task } from "../default-models.ts";
import { currentCards, type ModelRow } from "../model-takes.ts";
import {
  newId,
  studioHistory,
  type StudioEntry,
  type StudioKind,
} from "./studio-history";

/** Models the engine serves this work with (their cards' endpoints), loaded first. */
export function useServing(connection: Connection, engine: Engine, role: Role) {
  const all = engine.status?.models;
  const cards = useModelCards(connection, all);
  return useMemo(() => serving(all ?? [], role, cards), [all, role, cards]);
}

/** Keeps a chosen model that still exists, else the task's default (default-models.ts). */
export function useChosenModel(
  models: readonly ModelRow[],
  baseUrl: string,
  task: Task,
) {
  const [model, setModel] = useState("");
  useEffect(() => {
    if (models.some((m) => m.id === model)) return;
    const preset = modelFor(baseUrl, task, models, currentCards());
    if (preset.gone) sayGone(preset.gone);
    setModel(preset.model?.id ?? "");
  }, [models, model, baseUrl, task]);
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
  const [error, setError] = useState<{
    message: string;
    detail?: string;
  } | null>(null);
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
            // the server's sentence, however the route shaped it: a load says what is missing
            detail:
              e instanceof ApiError ? serverMessage(e) || undefined : undefined,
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

/** No model of the kind: what is missing and where to get one. */
export function NoModel({ className }: { className?: string }) {
  return (
    <StateMessage
      size="line"
      className={className}
      data-testid="studio-no-model"
      title={t("studio.noModel")}
      action={
        <Button size="sm" variant="secondary" asChild>
          <a href="#/models">{t("studio.noModelLink")}</a>
        </Button>
      }
    />
  );
}

/** The kind-filtered picker; with no model of the kind it says where to get one. */
export function StudioModelField({
  models,
  value,
  onChange,
  label,
}: {
  models: readonly {
    id: string;
    kind: string;
    loaded: boolean;
    size_gb?: number;
  }[];
  value: string;
  onChange: (id: string) => void;
  label: string;
}) {
  if (!models.length)
    return (
      <Field label={label}>
        <NoModel />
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

/**
 * The controls, what they make and what was made before, on YunUI's generation workspace. The action stays in sight; where the
 * room is narrow the part puts the stage first, so a stage with nothing in it (`empty`) is not shown there.
 */
export function StudioLayout({
  controls,
  action,
  empty = false,
  history,
  historyActions,
  children,
}: {
  controls: ReactNode;
  action: ReactNode;
  /** Nothing made, running or failed: the stage holds its placeholder only. */
  empty?: boolean;
  history?: ReactNode;
  historyActions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <GenerationWorkspace
      resizable
      controls={controls}
      primaryAction={action}
      stage={
        <div
          className={`min-w-0 space-y-6 ${empty ? "hidden @3xl:block" : ""}`}
        >
          {children}
        </div>
      }
      history={history}
      historyTitle={history ? t("studio.history") : undefined}
      historyActions={history ? historyActions : undefined}
      labels={{ controls: t("studio.controls"), resize: t("studio.resize") }}
    />
  );
}

/** What is set rarely is one press away, so that the main choices and the button stay in sight. */
export function MoreSettings({
  children,
  testId = "studio-more",
}: {
  children: ReactNode;
  testId?: string;
}) {
  return (
    <Collapsible>
      <CollapsibleTrigger asChild>
        <Button size="sm" variant="ghost" data-testid={testId}>
          <SlidersHorizontal className="size-4" />
          {t("studio.more")}
        </Button>
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="space-y-4 pt-3">{children}</div>
      </CollapsibleContent>
    </Collapsible>
  );
}

/** The buttons over a history: clear it, and whatever else the section has. */
export function HistoryActions({
  count,
  onClear,
  children,
}: {
  count: number;
  onClear: () => void;
  children?: ReactNode;
}) {
  return (
    <>
      {count > 0 && (
        <Button
          size="xs"
          variant="ghost"
          onClick={onClear}
          data-testid="studio-clear"
        >
          <Trash2 className="size-4" />
          {t("studio.clearHistory")}
        </Button>
      )}
      {children}
    </>
  );
}

type RunFailure = { message: string; detail?: string } | null;

/** A run that is going, failed or was cancelled, on YunUI's state message; nothing otherwise. */
export function RunState({
  busy,
  held = false,
  status,
  ask,
  onCancel,
  error,
  cancelled,
  onRetry,
  children,
}: {
  busy: boolean;
  /** The run stands still for other requests: nothing on it may move. */
  held?: boolean;
  status?: ReactNode;
  /** What was asked for. */
  ask?: ReactNode;
  onCancel?: () => void;
  error?: RunFailure;
  cancelled?: boolean;
  onRetry?: () => void;
  children?: ReactNode;
}) {
  const state = busy
    ? held
      ? "waiting"
      : "running"
    : error
      ? "failed"
      : cancelled
        ? "cancelled"
        : null;
  if (!state) return null;
  return (
    <ResultStage
      state={state}
      minHeight="14rem"
      preview={busy ? children : undefined}
      onCancel={onCancel}
      onRetry={onRetry}
      icon={held ? <Hourglass aria-hidden /> : undefined}
      error={error?.message}
      details={error?.detail}
      labels={{
        running: { title: status, description: ask },
        waiting: { title: status, description: ask },
        failed: { title: t("studio.failed") },
        cancelled: { title: t("studio.cancelled"), description: ask },
        cancel: t("studio.cancel"),
        retry: t("studio.retry"),
      }}
    />
  );
}

/**
 * The result area. Empty or running it holds `minH`; once it has a result (`filled`) it is as tall as the result, and a new run
 * keeps the height it had, so nothing below it moves.
 */
export function ResultSlot({
  children,
  filled = false,
  testId,
  minH = "min-h-80",
  progress,
  ...run
}: Omit<Parameters<typeof RunState>[0], "children"> & {
  children: ReactNode;
  /** What moves while the run goes on (a bar, a waveform). */
  progress?: ReactNode;
  filled?: boolean;
  testId?: string;
  minH?: string;
}) {
  const card = useRef<HTMLDivElement | null>(null);
  const kept = useRef(0);
  const { busy } = run;
  useEffect(() => {
    if (!busy && card.current) kept.current = card.current.offsetHeight;
  });
  return (
    <div
      ref={card}
      className={`${filled && !busy ? "" : minH} flex flex-col gap-3`}
      style={
        busy && filled && kept.current ? { minHeight: kept.current } : undefined
      }
      data-testid={testId}
    >
      <RunState {...run}>{progress}</RunState>
      <div className="flex min-h-0 flex-1 flex-col justify-center">
        {children}
      </div>
    </div>
  );
}

/** Entries of one kind from the browser history (all kinds without one), newest first; read again after any write. */
export function useStudioHistory(kind?: StudioKind) {
  const [entries, setEntries] = useState<StudioEntry[]>([]);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    let live = true;
    let latest = 0;
    const read = () => {
      const turn = ++latest;
      void studioHistory()
        .list(kind)
        .then((rows) => {
          if (!live || turn !== latest) return;
          setEntries(rows);
          setReady(true);
        })
        .catch(() => {});
    };
    read();
    const stop = studioHistory().subscribe(read);
    return () => {
      live = false;
      stop();
    };
  }, [kind]);
  const add = useCallback(
    async (e: Omit<StudioEntry, "id" | "kind" | "createdAt">) => {
      const of = kind as StudioKind;
      const entry: StudioEntry = {
        ...e,
        id: newId(of),
        kind: of,
        createdAt: Date.now(),
      };
      await studioHistory().put(entry);
      return entry;
    },
    [kind],
  );
  /** Rewrite one entry (a video job moving from queued to done, a favourite). */
  const update = useCallback(async (entry: StudioEntry) => {
    await studioHistory().put(entry);
  }, []);
  const remove = useCallback(async (id: string) => {
    await studioHistory().remove(id);
  }, []);
  const clear = useCallback(async () => {
    await studioHistory().clear(kind);
  }, [kind]);
  return { entries, ready, add, update, remove, clear };
}

/** Object URLs for the blobs of entries, one per entry for as long as it is listed (a re-read does not reload media). */
export function useBlobUrls(entries: readonly StudioEntry[]) {
  const made = useRef(new Map<string, string>());
  const [urls, setUrls] = useState<Record<string, string>>({});
  useEffect(() => {
    const cache = made.current;
    const kept = new Set<string>();
    for (const e of entries) {
      if (!e.blob) continue;
      kept.add(e.id);
      if (!cache.has(e.id)) cache.set(e.id, URL.createObjectURL(e.blob));
    }
    for (const [id, url] of cache)
      if (!kept.has(id)) {
        URL.revokeObjectURL(url);
        cache.delete(id);
      }
    setUrls(Object.fromEntries(cache));
  }, [entries]);
  useEffect(() => {
    const cache = made.current;
    return () => {
      cache.forEach((u) => URL.revokeObjectURL(u));
      cache.clear();
    };
  }, []);
  return urls;
}

/** A tile for a record that kept words only: a sheet with lines, no picture of anything. */
export const SHEET = `data:image/svg+xml,${encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" fill="none" stroke="#888" stroke-width="2" stroke-linecap="round"><path d="M34 26h24l10 10v38H34zM58 26v10h10M42 48h18M42 56h18M42 64h12"/></svg>',
)}`;

/** Every word of MediaGallery in the console's language. */
export function galleryLabels() {
  return {
    download: t("studio.download"),
    delete: t("studio.delete"),
    preview: t("studio.view"),
    retry: t("studio.retry"),
    favorite: t("studio.favorite"),
    unfavorite: t("studio.unfavorite"),
    gridView: t("studio.gridView"),
    listView: t("studio.listView"),
    failed: t("studio.failed"),
    failedShort: t("studio.failed"),
    expired: t("studio.expired"),
    expiredShort: t("studio.expired"),
    processing: t("studio.working"),
    starting: t("studio.starting"),
    today: t("studio.today"),
    yesterday: t("studio.yesterday"),
    undated: t("studio.undated"),
    date: (d: Date) =>
      d.toLocaleDateString(getLocale(), {
        year: "numeric",
        month: "long",
        day: "numeric",
      }),
  };
}

/** Every word of FileDropzone and its list in the console's language. */
export function dropLabels() {
  return {
    wrongType: t("studio.drop.wrongType"),
    tooLarge: (limit: string) => t("studio.drop.tooLarge", { limit }),
    tooMany: (n: number) => t("studio.drop.tooMany", { n }),
    dismiss: (name: string) => t("studio.drop.dismiss", { name }),
    queued: t("studio.starting"),
    uploading: t("studio.working"),
    done: t("studio.drop.chosen"),
    failed: t("studio.failed"),
    remove: (name: string) => t("studio.drop.remove", { name }),
    retry: (name: string) => t("studio.drop.retry", { name }),
    list: t("studio.drop.list"),
  };
}

/**
 * A section's history on YunUI's MediaGallery, as rows (pictures as a wall with `grid`): a sound plays in its row, a picture
 * or a sheet of words opens when pressed. Favourites are the same ones "all works" shows.
 */
export function MediaHistory({
  entries,
  onOpen,
  onRemove,
  onDownload,
  meta,
  grid = false,
}: {
  grid?: boolean;
  entries: readonly StudioEntry[];
  /** Put an entry back into the page. */
  onOpen?: (e: StudioEntry) => void;
  onRemove: (id: string) => void;
  onDownload?: (e: StudioEntry) => void;
  meta?: (e: StudioEntry) => ReactNode;
}) {
  const byId = new Map(entries.map((e) => [e.id, e]));
  const kindOf = (e: StudioEntry) =>
    e.blob && (e.kind === "speech" || e.kind === "transcribe")
      ? ("audio" as const)
      : ("image" as const);
  const items: MediaResult[] = entries.map((e) => ({
    id: e.id,
    url: "",
    // a record that kept words only is a written result
    ...(!e.blob && typeof e.meta.text === "string"
      ? { kind: "text" as const, text: e.meta.text }
      : { kind: kindOf(e) }),
    prompt: e.title,
    model: e.model,
    meta: meta?.(e),
    date: e.createdAt,
    favorite: e.meta.favorite === true,
  }));
  // the gallery asks for an address when a row comes near the view; each is made once and released with the page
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
    return url ?? SHEET;
  };
  const pick = (f: ((e: StudioEntry) => void) | undefined) =>
    f
      ? (i: MediaResult) => {
          const e = byId.get(i.id);
          if (e) f(e);
        }
      : undefined;
  return (
    <div data-testid="studio-history">
      <MediaGallery
        items={items}
        loadSrc={loadSrc}
        {...(grid ? {} : { viewMode: "list" as const, viewToggle: false })}
        groupByDate
        onPreview={pick(onOpen)}
        itemActions={
          onOpen
            ? (i) => {
                const e = byId.get(i.id);
                return e && i.kind === "audio" ? (
                  <IconButton
                    size="sm"
                    label={t("studio.open")}
                    icon={<FolderOpen />}
                    onClick={() => onOpen(e)}
                  />
                ) : null;
              }
            : undefined
        }
        onToggleFavorite={(i) => {
          const e = byId.get(i.id);
          if (e)
            void studioHistory().put({
              ...e,
              meta: { ...e.meta, favorite: !i.favorite },
            });
        }}
        onDelete={(i) => onRemove(i.id)}
        onDownload={pick(onDownload)}
        empty={
          <MediaEmptyState
            icon={History}
            title={t("studio.historyEmptyTitle")}
            description={t("studio.historyEmpty")}
          />
        }
        labels={galleryLabels()}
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

/** The seed of a run: typed, drawn by the dice, or cleared back to random. */
export function SeedField({
  value,
  onChange,
  ...field
}: {
  value: string;
  onChange: (value: string) => void;
  id?: string;
}) {
  return (
    <div className="flex items-center gap-1">
      <NumberInput
        {...field}
        className="min-w-0 flex-1"
        allowEmpty
        steppers={false}
        min={0}
        max={2147483647}
        aria-label={t("studio.seed")}
        value={value === "" ? undefined : Number(value)}
        onChange={(v) => onChange(v === undefined ? "" : String(v))}
        placeholder={t("studio.random")}
      />
      <IconButton
        size="sm"
        label={t("studio.seedRoll")}
        icon={<Dices />}
        onClick={() => onChange(String(Math.floor(Math.random() * 2 ** 31)))}
      />
      <IconButton
        size="sm"
        label={t("studio.seedClear")}
        icon={<X />}
        disabled={value === ""}
        onClick={() => onChange("")}
      />
    </div>
  );
}
