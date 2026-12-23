import { ApiError, requestJson, type Connection } from "./api.ts";

/** Returned by every call below on a server that predates the route (404/405). */
export const UNSUPPORTED = "unsupported" as const;
export type Unsupported = typeof UNSUPPORTED;

const rec = (v: unknown): Record<string, unknown> =>
  v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : {};
const num = (v: unknown): number | null =>
  typeof v === "number" && Number.isFinite(v) ? v : null;
const str = (v: unknown): string | null => (typeof v === "string" ? v : null);
const strs = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];

export const isUnsupported = (e: unknown): boolean =>
  e instanceof ApiError && (e.status === 404 || e.status === 405);

/** Run a call; a missing route becomes "unsupported" instead of an error. */
export async function orUnsupported<T>(
  call: () => Promise<T>,
): Promise<T | Unsupported> {
  try {
    return await call();
  } catch (e) {
    if (isUnsupported(e)) return UNSUPPORTED;
    throw e;
  }
}

// ── downloads ──────────────────────────────────────────────────────────

export type DownloadState =
  "queued" | "running" | "paused" | "done" | "failed" | "cancelled";

export type DownloadJob = {
  id: string;
  repo: string;
  revision: string | null;
  patterns: string[];
  state: DownloadState;
  error: string | null;
  path: string | null;
  bytesTotal: number | null;
  bytesDone: number | null;
  filesTotal: number | null;
  filesDone: number | null;
  activeFiles: string[];
  rateBps: number | null;
  etaS: number | null;
  created: number | null;
  started: number | null;
  finished: number | null;
  registered: boolean;
  alreadyPresent: boolean;
  /** Place among the waiting downloads (0 = next); null when not waiting or not said. */
  queuePosition: number | null;
};

const STATES: readonly string[] = [
  "queued",
  "running",
  "paused",
  "done",
  "failed",
  "cancelled",
];
export const isActive = (j: Pick<DownloadJob, "state">) =>
  j.state === "queued" || j.state === "running";

export function parseJob(raw: unknown): DownloadJob {
  const r = rec(raw);
  const state = str(r.state) ?? "";
  return {
    id: str(r.id) ?? "",
    repo: str(r.repo) ?? "",
    revision: str(r.revision),
    patterns: strs(r.allow_patterns),
    state: (STATES.includes(state) ? state : "failed") as DownloadState,
    error: str(r.error),
    path: str(r.path),
    bytesTotal: num(r.bytes_total),
    bytesDone: num(r.bytes_done),
    filesTotal: num(r.files_total),
    filesDone: num(r.files_done),
    activeFiles: strs(r.active_files),
    rateBps: num(r.rate_bps),
    etaS: num(r.eta_s),
    created: num(r.created),
    started: num(r.started),
    finished: num(r.finished),
    registered: r.registered === true,
    alreadyPresent: r.already_present === true,
    queuePosition: num(r.queue_position),
  };
}

export type DownloadList = {
  jobs: DownloadJob[];
  active: number;
  freeBytes: number | null;
  modelsDir: string | null;
};

export function parseDownloads(raw: unknown): DownloadList {
  const r = rec(raw);
  const jobs = (Array.isArray(r.downloads) ? r.downloads : []).map(parseJob);
  return {
    jobs,
    active: num(r.active) ?? jobs.filter(isActive).length,
    freeBytes: num(r.free_bytes),
    modelsDir: str(r.models_dir),
  };
}

export type DownloadRequest = {
  repo: string;
  revision?: string;
  allow_patterns?: string[];
};

export const listDownloads = (c: Connection, signal?: AbortSignal) =>
  orUnsupported(async () =>
    parseDownloads(
      await requestJson<unknown>(c, "/yunshu/downloads", { signal }),
    ),
  );

export const startDownload = (c: Connection, body: DownloadRequest) =>
  requestJson<unknown>(c, "/yunshu/downloads", {
    method: "POST",
    body,
    timeoutMs: 60_000, // the hub is asked for the file list before the 202
  }).then(parseJob);

/** What a repository would take, before it is downloaded (`GET /v1/yunshu/downloads/fit`). */
export type RepoFit = {
  downloadBytes: number;
  diskFreeBytes: number;
  diskNeededBytes: number;
  diskOk: boolean;
  /** null when the repository holds no weights the engine can size. */
  memory: {
    verdict: "fits" | "tight" | "wont_fit";
    reason: string;
    notes: string[];
    weightsBytes: number;
    memoryBytes: number;
  } | null;
};
export function parseRepoFit(raw: unknown): RepoFit {
  const r = rec(raw),
    m = rec(r.memory),
    verdict = str(m.verdict);
  return {
    downloadBytes: num(r.download_bytes) ?? 0,
    diskFreeBytes: num(r.disk_free_bytes) ?? 0,
    diskNeededBytes: num(r.disk_needed_bytes) ?? 0,
    diskOk: r.disk_ok !== false,
    memory:
      verdict === "fits" || verdict === "tight" || verdict === "wont_fit"
        ? {
            verdict,
            reason: str(m.reason) ?? "",
            notes: (Array.isArray(m.notes) ? m.notes : []).map(String),
            weightsBytes: num(m.weights_bytes) ?? 0,
            memoryBytes: num(m.memory_bytes) ?? 0,
          }
        : null,
  };
}
export const getRepoFit = (
  c: Connection,
  repo: string,
  revision: string,
  patterns: readonly string[],
  signal?: AbortSignal,
) => {
  return requestJson<unknown>(c, "/yunshu/downloads/fit", {
    search: {
      repo,
      ...(revision ? { revision } : {}),
      allow_patterns: patterns,
    },
    signal,
    timeoutMs: 30_000,
  }).then(parseRepoFit);
};

/** A model known to work, with whether it fits this Mac (`GET /v1/yunshu/starters`). */
export type Starter = {
  repo: string;
  weightsGb: number;
  verdict: "fits" | "tight" | "wont_fit";
  recommended: boolean;
};
export const getStarters = (c: Connection, signal?: AbortSignal) =>
  requestJson<unknown>(c, "/yunshu/starters", { signal }).then((raw) => {
    const data = rec(raw).data;
    return (Array.isArray(data) ? data : []).flatMap((item): Starter[] => {
      const r = rec(item),
        repo = str(r.repo),
        verdict = str(r.verdict);
      return repo &&
        (verdict === "fits" || verdict === "tight" || verdict === "wont_fit")
        ? [
            {
              repo,
              verdict,
              weightsGb: num(r.weights_gb) ?? 0,
              recommended: r.recommended === true,
            },
          ]
        : [];
    });
  });

/** One repository found on the Hugging Face hub (`GET /v1/yunshu/downloads/search`). */
export type HubResult = {
  repo: string;
  downloads: number | null;
  likes: number | null;
  pipeline: string | null;
};
export const searchHub = (
  c: Connection,
  q: string,
  signal?: AbortSignal,
): Promise<HubResult[]> =>
  requestJson<unknown>(c, "/yunshu/downloads/search", {
    search: { q, limit: "12" },
    timeoutMs: 20_000,
    signal,
  }).then((body) =>
    (Array.isArray(rec(body).data)
      ? (rec(body).data as unknown[])
      : []
    ).flatMap((x) => {
      const r = rec(x);
      const repo = str(r.repo);
      return repo
        ? [
            {
              repo,
              downloads: num(r.downloads),
              likes: num(r.likes),
              updated: str(r.updated),
              pipeline: str(r.pipeline),
            },
          ]
        : [];
    }),
  );

export const cancelDownload = (c: Connection, id: string) =>
  requestJson<unknown>(c, `/yunshu/downloads/${encodeURIComponent(id)}`, {
    method: "DELETE",
  }).then(parseJob);

const downloadAction =
  (action: "pause" | "resume" | "first") => (c: Connection, id: string) =>
    requestJson<unknown>(
      c,
      `/yunshu/downloads/${encodeURIComponent(id)}/${action}`,
      { method: "POST" },
    ).then(parseJob);
/** Stop a transfer and keep the job; `resume` continues from what is on disk; `first` makes it the next one. */
export const pauseDownload = downloadAction("pause");
export const resumeDownload = downloadAction("resume");
export const downloadFirst = downloadAction("first");

/** The 507 body: how much was needed, how much is free, and where. */
export type DiskShortfall = {
  needed: number | null;
  free: number | null;
  path: string | null;
};
export function diskShortfall(e: unknown): DiskShortfall | null {
  if (!(e instanceof ApiError) || e.status !== 507) return null;
  const d = rec(e.detail);
  return {
    needed: num(d.needed_bytes),
    free: num(d.free_bytes),
    path: str(d.path),
  };
}

/** Parse `a, b` or one-per-line glob patterns; empty input means the whole repo. */
export function parsePatterns(text: string): string[] {
  return text
    .split(/[\n,]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

export const REPO_RE = /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/;

// ── local inventory ────────────────────────────────────────────────────

export type LocalModel = {
  id: string;
  path: string;
  source: string | null;
  sizeBytes: number | null;
  modelType: string | null;
  kind: string | null;
  /** Engine-derived name, developer and modalities (model_identity.py); null on an older engine. */
  displayName: string | null;
  developer: string | null;
  developerHfOwner: string | null;
  inputModalities: string[];
  outputModalities: string[];
  architecture: string | null;
  parameters: string | null;
  quantBits: number | null;
  contextLength: number | null;
  capabilities: string[];
  complete: boolean;
  completeReason: string | null;
  registeredAs: string | null;
  loaded: boolean;
};

export type LocalInventory = {
  models: LocalModel[];
  totalBytes: number | null;
  modelsDir: string | null;
  freeBytes: number | null;
};

export function parseLocal(raw: unknown): LocalInventory {
  const r = rec(raw);
  return {
    models: (Array.isArray(r.models) ? r.models : []).map((m) => {
      const x = rec(m);
      return {
        id: str(x.id) ?? str(x.path) ?? "",
        path: str(x.path) ?? "",
        source: str(x.source),
        sizeBytes: num(x.size_bytes),
        modelType: str(x.model_type),
        kind: str(x.kind),
        displayName: str(x.display_name),
        developer: str(x.developer),
        developerHfOwner: str(x.developer_hf_owner),
        inputModalities: strs(x.input_modalities),
        outputModalities: strs(x.output_modalities),
        architecture: str(x.architecture),
        parameters: typeof x.parameters === "string" ? x.parameters : null,
        quantBits: num(rec(x.quantization).bits),
        contextLength: num(x.context_length),
        capabilities: strs(x.capabilities),
        complete: x.complete === true,
        completeReason: str(x.complete_reason),
        registeredAs: str(x.registered_as),
        loaded: x.loaded === true,
      };
    }),
    totalBytes: num(r.total_bytes),
    modelsDir: str(r.models_dir),
    freeBytes: num(r.free_bytes),
  };
}

export const listLocalModels = (
  c: Connection,
  refresh = false,
  signal?: AbortSignal,
) =>
  orUnsupported(async () =>
    parseLocal(
      await requestJson<unknown>(c, "/yunshu/models/local", {
        signal,
        timeoutMs: 30_000,
        search: refresh ? { refresh: "true" } : undefined,
      }),
    ),
  );

// ── fit ────────────────────────────────────────────────────────────────

export type FitVerdict = "fits" | "tight" | "wont_fit";
export type FitResult = {
  model: string;
  verdict: FitVerdict;
  reason: string | null;
  weightsBytes: number | null;
  kvReserveBytes: number | null;
  neededBytes: number | null;
  budgetBytes: number | null;
  usedBytes: number | null;
  freeBytes: number | null;
  freeAfterEvictBytes: number | null;
  wouldEvict: string[];
  loaded: boolean;
  estimated: boolean;
};

export function parseFit(raw: unknown): FitResult {
  const r = rec(raw);
  const v = str(r.verdict);
  return {
    model: str(r.model) ?? "",
    verdict: v === "tight" || v === "wont_fit" ? v : "fits",
    reason: str(r.reason),
    weightsBytes: num(r.weights_bytes),
    kvReserveBytes: num(r.kv_reserve_bytes),
    neededBytes: num(r.needed_bytes),
    budgetBytes: num(r.budget_bytes),
    usedBytes: num(r.used_bytes),
    freeBytes: num(r.free_bytes),
    freeAfterEvictBytes: num(r.free_bytes_after_evict),
    wouldEvict: strs(r.would_evict),
    loaded: r.loaded === true,
    estimated: rec(r.basis).estimated !== false,
  };
}

/** The dry-run load check. "unsupported" on an older server or a single-model server (400/404). */
export const getFit = (c: Connection, id: string, signal?: AbortSignal) =>
  orUnsupported(async () => {
    try {
      return parseFit(
        await requestJson<unknown>(
          c,
          `/yunshu/models/${encodeURIComponent(id)}/fit`,
          { signal },
        ),
      );
    } catch (e) {
      // 400 = single-model server without a model manager: nothing to check against.
      if (e instanceof ApiError && e.status === 400)
        throw new ApiError("", 404);
      throw e;
    }
  });

// ── prepare (faster cold start) ────────────────────────────────────────

export type PrepareJob = {
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  bytesDone: number;
  bytesTotal: number;
  etaS: number | null;
  error: string | null;
};

export type PrepareStatus = {
  applicable: boolean;
  prepared: boolean;
  storage: string | null;
  tableBytes: number | null;
  neededBytes: number | null;
  freeBytes: number | null;
  preparedBytes: number | null;
  job: PrepareJob | null;
};

export function parsePrepare(raw: unknown): PrepareStatus {
  const r = rec(raw);
  const j = r.job ? rec(r.job) : null;
  const state = str(j?.state) ?? "";
  return {
    applicable: r.applicable === true,
    prepared: r.prepared === true,
    storage: str(r.storage),
    tableBytes: num(r.table_bytes),
    neededBytes: num(r.needed_bytes),
    freeBytes: num(r.free_bytes),
    preparedBytes: num(r.prepared_bytes),
    job: j
      ? {
          state: (STATES.includes(state)
            ? state
            : "failed") as PrepareJob["state"],
          bytesDone: num(j.bytes_done) ?? 0,
          bytesTotal: num(j.bytes_total) ?? 0,
          etaS: num(j.eta_s),
          error: str(j.error),
        }
      : null,
  };
}

const prepareUrl = (id: string) =>
  `/yunshu/models/${encodeURIComponent(id)}/prepare`;

export const getPrepare = (c: Connection, id: string, signal?: AbortSignal) =>
  orUnsupported(async () =>
    parsePrepare(await requestJson<unknown>(c, prepareUrl(id), { signal })),
  );

export const startPrepare = (c: Connection, id: string) =>
  requestJson<unknown>(c, prepareUrl(id), { method: "POST" }).then(
    parsePrepare,
  );

/** Cancels a running repack; with none running it removes the prepared copy. */
export const cancelOrRemovePrepare = (c: Connection, id: string) =>
  requestJson<unknown>(c, prepareUrl(id), { method: "DELETE" }).then(
    parsePrepare,
  );
