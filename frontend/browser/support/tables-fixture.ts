import { quietFeed } from "./quiet-feed";
import type { BrowserContext } from "@playwright/test";
// Fixture rows for every console table page (copied from the hover-affordance audit fixtures), shared by the table-alignment spec.
const GB = 2 ** 30;
const T = 1_800_000_000;

/** In `real` mode every name / id / path a table row shows is padded with a 32-hex tail, so no cell can hide behind a short fixture string. */
const PADDED = new Set([
  "id",
  "name",
  "model",
  "model_id",
  "repo",
  "repo_id",
  "request_id",
  "key",
  "key_id",
  "path",
  "label",
  "hash",
  "prefix",
]);
const TAIL = "-0f3a9c1d5b7e2a4c8d6f0b1e3a5c7d9f";
const pad = (v: unknown): unknown =>
  Array.isArray(v)
    ? v.map(pad)
    : v && typeof v === "object"
      ? Object.fromEntries(
          Object.entries(v).map(([k, x]) => [
            k,
            real &&
            PADDED.has(k) &&
            typeof x === "string" &&
            x.length > 0 &&
            x.length < 60 &&
            // a model of usual length stays as the test named it
            !(x === real.model && x.length < 16) &&
            !x.startsWith("req_")
              ? x + TAIL
              : pad(x),
          ]),
        )
      : v;

export const json = (body: unknown, status = 200) => ({
  status,
  contentType: "application/json",
  body: JSON.stringify(pad(body)),
});

const models = [
  {
    id: "org/qwen-mlx",
    type: "text",
    kind: "llm",
    loaded: true,
    loading: false,
    pinned: true,
    size_gb: 8,
    expires_in_s: null,
  },
  {
    id: "org/vision-vlm",
    type: "vision-vlm",
    kind: "vlm",
    loaded: true,
    loading: false,
    pinned: false,
    size_gb: 10,
    expires_in_s: 900,
  },
  {
    id: "org/loading-mlx",
    type: "text",
    kind: "llm",
    loaded: false,
    loading: true,
    pinned: false,
    size_gb: 6,
    expires_in_s: null,
  },
  {
    id: "org/idle-mlx",
    type: "text",
    kind: "llm",
    loaded: false,
    loading: false,
    pinned: false,
    size_gb: 4,
    expires_in_s: null,
  },
];

const items = [
  {
    request_id: "qa-queue-01",
    elapsed_s: 6.2,
    phase: "queued",
    model: "org/qwen-mlx",
    queue_position: 2,
    queue_est_wait_ms: 1800,
  },
  {
    request_id: "qa-prefill-01",
    elapsed_s: 3.4,
    phase: "prefill",
    model: "org/qwen-mlx",
    prompt_tokens: 4000,
    cached_tokens: 1000,
    processed_tokens: 2500,
    percent: 62.5,
    eta_s: 1.2,
    tokens_per_second: 900,
  },
  {
    request_id: "qa-decode-01",
    elapsed_s: 9,
    phase: "decode",
    model: "org/qwen-mlx",
    prompt_tokens: 600,
    cached_tokens: 200,
    completion_tokens: 42,
    tokens_per_second: 28.5,
  },
];

/** Real-shaped requests (the engine's `req_` + 24 hex, a long checkpoint name, mixed outcomes) instead of the short fixture ids. */
let real: { model: string } | null = null;
const hex = (seed: number, n = 32) =>
  Array.from({ length: n }, (_, k) =>
    ((seed * 2654435761 + k * 40503 + k * k * 7) % 16).toString(16),
  ).join("");
const realId = (i: number) => `req_${hex(i + 11)}`;
const MODEL = () => real?.model ?? "org/qwen-mlx";

const liveItems = () =>
  items.map((it, k) =>
    real ? { ...it, request_id: realId(100 + k), model: real.model } : it,
  );

const ring = (i: number) => ({
  request_id: real
    ? realId(i)
    : `ring-req-0123456789abcdef-${String(i).padStart(3, "0")}`,
  t: T - i * 7,
  path: "/v1/chat/completions",
  model: MODEL(),
  status: i % 5 === 0 ? 500 : 200,
  finish_reason: "stop",
  stream: true,
  t0_wall: T - 10 - i * 7,
  offsets_ms: {
    arrive: 0,
    admit: 40,
    first_token: 340,
    last_token: 2340,
    done: 2360,
  },
  queue_wait_ms: 40,
  ttft_ms: 300 + i * 11,
  // long agent conversations are the usual load: five and six digit prompts, all cached
  prompt_tokens: real ? (i % 2 ? 88_336 : 246_120) : 4000,
  cached_tokens: real ? (i % 2 ? 88_300 : 246_100) : 1000,
  completion_tokens: real ? 9_782 : 80,
  prefill_tps: 800,
  decode_tps: 40,
  cache: { tier: "ram", reload_ms: null },
  speculative: { mode: "mtp", acceptance_rate: 0.8, rounds: 20 },
  cancelled: real ? i % 7 === 0 : false,
});

const cfgRow = (o: Record<string, unknown>) => ({
  value: null,
  default: null,
  source: "default",
  stability: "stable",
  category: "server",
  description: "A setting.",
  type: "str",
  choices: [],
  applies: "live",
  minimum: null,
  secret: false,
  ...o,
});

const logRec = (id: number, level: string, msg: string) => ({
  id,
  t: T + id,
  level,
  logger: id % 2 ? "yunshu.engine" : "uvicorn.access",
  msg,
});
const logs = [
  logRec(1, "INFO", "model loaded org/qwen-mlx"),
  logRec(2, "WARNING", "memory pressure 0.91"),
  logRec(3, "ERROR", "request failed"),
  ...Array.from({ length: 30 }, (_, i) => logRec(4 + i, "INFO", `step ${i}`)),
];

const dl = (id: string, state: string, over: Record<string, unknown> = {}) => ({
  id,
  repo: `org/${id}`,
  revision: null,
  allow_patterns: null,
  state,
  error: state === "failed" ? "ConnectionError: reset" : null,
  path: `/models/org/${id}`,
  bytes_total: 8 * GB,
  bytes_done: 3 * GB,
  files_total: 12,
  files_done: 3,
  active_files: [],
  rate_bps: state === "running" ? 45 * 2 ** 20 : null,
  eta_s: state === "running" ? 108 : null,
  created: 1,
  started: 1,
  finished: null,
  registered: false,
  already_present: false,
  ...over,
});

export async function installTables(
  context: BrowserContext,
  opts: { real?: { model: string } } = {},
) {
  real = opts.real ?? null;
  if (!real) await quietFeed(context);
  await context.addInitScript(() => {
    localStorage.setItem("yunshu.console.url", location.origin);
  });
  await context.route("**/openapi.json", (r) =>
    r.fulfill(
      json({
        paths: {
          "/v1/chat/completions": {
            post: {
              summary: "Create a chat completion",
              tags: ["chat"],
              operationId: "chat",
            },
          },
          "/v1/models": {
            get: {
              summary: "List the models",
              tags: ["models"],
              operationId: "models",
            },
          },
          "/v1/yunshu/status": {
            get: {
              summary: "Engine status and live requests",
              tags: ["yunshu"],
              operationId: "status",
            },
          },
        },
      }),
    ),
  );
  await context.route("**/v1/**", async (route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    const method = req.method();
    const nf = () => route.fulfill(json({ detail: "Not Found" }, 404));
    if (method !== "GET") return nf();
    if (path === "/v1/yunshu/qa/runs")
      return route.fulfill(
        json({
          object: "list",
          data: [
            {
              run_id: "20261115-120000-abc12345-inproc",
              tier: "merge",
              device: "inproc",
              verdict: "FAIL",
              commit_sha: "abc12345deadbeef",
              started: T + 100,
              wall_s: 12.5,
              cells: { PASS: 7, FAIL: 1 },
            },
            {
              run_id: "20261115-110000-0123abcd-inproc",
              tier: "merge",
              device: "inproc",
              verdict: "PASS",
              commit_sha: "0123abcdcafe0000",
              started: T,
              wall_s: 11,
              cells: { PASS: 8 },
            },
          ],
        }),
      );
    if (path === "/v1/yunshu/qa/coverage")
      return route.fulfill(
        json({
          runs_considered: 2,
          items: 10,
          by_kind: {
            route: { PASS: 3, FAIL: 1 },
            cli: { PASS: 5, EXCLUDED: 1 },
          },
          totals: { PASS: 8, FAIL: 1, EXCLUDED: 1 },
        }),
      );
    if (/^\/v1\/yunshu\/qa\/runs\/[^/]+\/cells$/.test(path))
      return route.fulfill(json({ object: "list", data: [] }));
    switch (path) {
      case "/v1/yunshu/status":
        return route.fulfill(
          json({
            object: "yunshu.status",
            version: "fixture-1.0",
            state: "ready",
            observe: true,
            uptime_s: 93_784,
            load_error: null,
            models,
            memory: {
              active_gb: 25,
              cache_gb: 2,
              peak_gb: 30,
              total_gb: 64,
              pressure: 0.3,
            },
            requests: {
              active: 3,
              queued: 1,
              prefill: 1,
              decode: 1,
              items: liveItems(),
            },
            last: {
              request_id: "qa-done-1",
              prompt_tokens: 1000,
              completion_tokens: 201,
              cached_tokens: 250,
              prefill_tps: 800,
              decode_tps: 41,
              ttft_ms: 310,
              t: T,
              speculative: { mode: "mtp", acceptance_rate: 0.82, rounds: 12 },
            },
            throughput: {
              window_s: 60,
              requests: 4,
              prompt_tokens: 4000,
              completion_tokens: 800,
              live_decode_tps: 34,
              cold_prefill_tps: 800,
              window_decode_tps: 35,
            },
          }),
        );
      case "/v1/yunshu/requests/recent":
        return route.fulfill(
          json({
            object: "list",
            data: Array.from({ length: 14 }, (_, i) => ring(i + 1)),
            count: 14,
            capacity: 512,
          }),
        );
      case "/v1/yunshu/config":
        return route.fulfill(
          json({
            object: "yunshu.config",
            settings: [
              cfgRow({
                name: "YUNSHU_LOG_LEVEL",
                value: "INFO",
                default: "INFO",
                type: "enum",
                choices: ["DEBUG", "INFO", "WARNING"],
                description: "Log level.",
              }),
              cfgRow({
                name: "YUNSHU_QUEUE_LIMIT",
                value: 64,
                default: 64,
                type: "int",
                minimum: 0,
                description: "Requests in flight at once.",
              }),
              cfgRow({
                name: "YUNSHU_PREFIX_MAX_ENTRIES",
                value: 64,
                default: 64,
                type: "int",
                minimum: 1,
                applies: "reload",
              }),
              cfgRow({
                name: "YUNSHU_PREFILL_GDN",
                value: false,
                default: false,
                type: "bool",
                stability: "experimental",
              }),
            ],
            warnings: [],
            experimental_count: 1,
            experimental_max: 8,
          }),
        );
      case "/v1/yunshu/service":
        return route.fulfill(
          json({
            label: "ai.yunshu.server",
            plist: "/Users/me/Library/LaunchAgents/ai.yunshu.server.plist",
            installed: true,
            loaded: true,
            pid: 4242,
            state: "running",
            last_exit_code: 0,
            log: "/Users/me/.yunshu/logs/service.log",
            under_launchd: true,
            version: "0.1.4",
            uptime_s: 93784,
            cli: {
              status: "yunshu service status",
              restart: "yunshu service restart",
              install: "yunshu service install",
            },
          }),
        );
      case "/v1/yunshu/cors":
        return route.fulfill(
          json({
            origins: ["http://localhost:3000", "http://localhost:8000"],
            wildcard: false,
            credentials: true,
            source: "default",
            default: "http://localhost:3000,http://localhost:8000",
            warnings: [],
          }),
        );
      case "/v1/yunshu/keys":
        return route.fulfill(
          json({
            object: "list",
            data: [
              {
                id: "key_aaa",
                name: "laptop",
                prefix: "ysk-ab12",
                created: 1790000000,
                enabled: true,
                scopes: ["infer"],
                expires: null,
                expired: false,
                quotas: {
                  requests_per_day: 1000,
                  tokens_per_day: null,
                  max_concurrent: 2,
                },
                last_used: T - 120,
                window: { requests: 640, tokens: 120000, inflight: 0 },
              },
              {
                id: "key_bbb",
                name: "CI",
                prefix: "ysk-cd34",
                created: 1790000000,
                enabled: false,
                scopes: ["infer", "admin"],
                expires: T + 86400 * 20,
                expired: false,
                quotas: {
                  requests_per_day: null,
                  tokens_per_day: 500000,
                  max_concurrent: null,
                },
                last_used: null,
                window: { requests: 0, tokens: 0, inflight: 0 },
              },
            ],
          }),
        );
      case "/v1/yunshu/usage":
        return route.fulfill(
          json({
            object: "list",
            data: Array.from({ length: 10 }, (_, i) => ({
              key: "key_aaa",
              name: "laptop",
              day: new Date(Date.now() - i * 86400000)
                .toISOString()
                .slice(0, 10),
              requests: 100 + i * 17,
              prompt_tokens: 40000 + i * 900,
              completion_tokens: 9000,
              cached_tokens: 0,
              errors: 0,
            })),
          }),
        );
      case "/v1/yunshu/logs":
        return route.fulfill(
          json({
            records: logs,
            next_id: logs.length,
            dropped: 0,
            capacity: 2000,
            server_time: T + 70,
          }),
        );
      case "/v1/yunshu/logs/stream":
        return route.fulfill({
          status: 200,
          contentType: "text/event-stream",
          body: ": keepalive\n\n",
        });
      case "/v1/yunshu/downloads":
        return route.fulfill(
          json({
            downloads: [
              dl("running-one", "running"),
              dl("broken", "failed"),
              dl("finished", "done", {
                bytes_done: 8 * GB,
                files_done: 12,
                registered: true,
              }),
            ],
            active: 1,
            free_bytes: 212 * GB,
            models_dir: "/Users/me/.yunshu/models",
          }),
        );
      case "/v1/yunshu/models/local":
        return route.fulfill(
          json({
            models: [
              {
                id: "org/on-disk",
                path: "/models/org/on-disk",
                source: "models_dir",
                size_bytes: 4.4 * GB,
                model_type: "qwen3",
                kind: "llm",
                architecture: "Qwen3",
                parameters: "8B",
                quantization: { bits: 4, group_size: 64 },
                context_length: 32768,
                capabilities: ["tools", "reasoning"],
                complete: true,
                complete_reason: null,
                registered_as: null,
                loaded: false,
              },
              {
                id: "org/qwen-mlx",
                path: "/models/org/qwen-mlx",
                source: "models_dir",
                size_bytes: 8 * GB,
                complete: true,
                registered_as: "org/qwen-mlx",
                loaded: true,
              },
            ],
            total_bytes: 12 * GB,
            models_dir: "/models",
            free_bytes: 212 * GB,
          }),
        );
      case "/v1/yunshu/cache/tiers":
        return route.fulfill(
          json({
            enabled: true,
            caches: [
              {
                model: "org/qwen-mlx",
                tiers: [
                  {
                    name: "ram",
                    used_bytes: 2.4 * GB,
                    cap_bytes: 8 * GB,
                    entries: 14,
                    hits: 80,
                  },
                  {
                    name: "ssd",
                    used_bytes: 12 * GB,
                    cap_bytes: 64 * GB,
                    entries: 31,
                    hits: 9,
                  },
                ],
                lookups: { hit: 95, miss: 25, by_tier: { ram: 80, ssd: 15 } },
                entries: Array.from({ length: 12 }, (_, i) => ({
                  key: (0xa1b2c3d4 + i * 4097).toString(16).padStart(8, "0"),
                  tokens: 1000 + i * 700,
                  bytes: (200 + i * 30) * 1e6,
                  tier: i % 4 === 0 ? "warm" : "ram",
                  lru_rank: i,
                  hits: i % 5,
                  last_hit_age_s: i % 3 === 0 ? null : i * 41,
                })),
                entries_truncated: false,
              },
            ],
          }),
        );
      default:
        return nf();
    }
  });
  await context.route("**/debug/**", (r) => {
    if (new URL(r.request().url()).pathname === "/debug/requests")
      return r.fulfill(
        json({
          active: 2,
          in_flight: liveItems().map((i) => ({
            request_id: i.request_id,
            has_stats: true,
            phase: i.phase,
            generated: 42,
            t_admit_ms: 5,
            t_first_ms: 900,
          })),
        }),
      );
    if (new URL(r.request().url()).pathname === "/debug/kv-cache")
      return r.fulfill(
        json({
          caches: [
            {
              model_id: "org/qwen-mlx",
              apc: {
                token_hit_rate: 0.62,
                resident_bytes: 2.4 * GB,
                disk_bytes: 12 * GB,
              },
            },
            {
              model_id: "org/vision-vlm",
              apc: {
                token_hit_rate: 0.1,
                resident_bytes: 0.4 * GB,
                disk_bytes: 0,
              },
            },
          ],
        }),
      );
    return r.fulfill(json({ enabled: true, uptime_s: 12 }));
  });
}
