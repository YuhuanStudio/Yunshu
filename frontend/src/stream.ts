import { readTurn } from "./next-turn.ts";
import type { GeneratedImage } from "./chat/generated-image.ts";
import { contentText, mcpItemEvent, type McpEvent } from "./mcp-events.ts";
import { failureMessage, statusMessage } from "./errors.ts";
import { refusalWords } from "./refusal.ts";
import { t } from "./i18n/index.ts";
import { randomId } from "./secure-context.ts";

export interface StreamConnection {
  baseUrl: string;
  token: string;
}

export interface CompletionMessage {
  role: string;
  content:
    | string
    | readonly (
        | { type: "text"; text: string }
        | { type: "image_url"; image_url: { url: string } }
        | { type: "file"; file: { filename: string; file_data: string } }
        | { type: "video_url"; video_url: { url: string } }
        | { type: "input_audio"; input_audio: { data: string; format: string } }
      )[];
  /** Responses only: items of this turn (a drawn picture's call) that stand before the message. */
  items?: readonly unknown[];
}

/** Messages cannot omit max_tokens; this is the console's own ceiling for the field. */
export const MESSAGES_DEFAULT_MAX_TOKENS = 32768;

export interface CompletionBody {
  model: string;
  messages: CompletionMessage[];
  temperature: number;
  /** Omitted = the model's own limit (Messages requires one: see `MESSAGES_DEFAULT_MAX_TOKENS`). */
  max_tokens?: number;
  stream?: boolean;
  enable_thinking?: boolean;
  reasoning_effort?: "low" | "medium" | "high";
  response_format?: { type: "json_object" };
  /** Chat dialect only: ask for the probability of every chosen token (and its runner-ups). */
  logprobs?: boolean;
  top_logprobs?: number;
  stream_options?: { include_usage: boolean };
  top_p?: number;
  top_k?: number;
  min_p?: number;
  repetition_penalty?: number;
  seed?: number;
  /** What the person named: the model must use it. */
  toolChoice?: unknown;
  /** The tools of a server that may be used, when one was named. */
  mcpTools?: Record<string, string[]>;
  /** Let the server search the web before it answers: each dialect gets its own web search switch. */
  webSearch?: boolean;
  /** Chat only: the reply is also spoken, in this voice (`modalities: ["text","audio"]`). */
  speak?: { voice: string };
  /** Messages only: the server fetches pages the model asks for (`web_fetch_20250910`). */
  webFetch?: boolean;
  /** Responses and Messages: the server runs the model's code in a sandbox. */
  codeInterpreter?: boolean;
  /** Responses only: the model may draw pictures with this image model. */
  imageGeneration?: { model: string };
  /** Names of configured MCP servers whose tools the model may use. */
  mcp?: string[];
  /** Responses only: items of a paused reply and the answers to its approval requests, sent after the messages. */
  mcpReplay?: unknown[];
}

/** A page the reply cites. */
export interface WebSource {
  url: string;
  title: string;
  /** Where the citation sits in the reply text (`[n]` marker), when the API says so. */
  start?: number;
  end?: number;
}

/** Progress of one server-side web search (the query is known once the model has written it). */
export interface SearchProgress {
  /** The call it is about, when the API names it. */
  id?: string;
  status: "searching" | "completed" | "failed";
  /** Results the tool returned, when the API says how many. */
  count?: number;
  /** Client clock (ms) when this event arrived, and when the call started / ended. */
  at?: number;
  startedAt?: number;
  endedAt?: number;
  /** What the tool works on: the search query, or the address being fetched. */
  query?: string;
  /** How much reasoning and answer had arrived when the call started: the reply is drawn in that order. */
  offset?: { reasoning: number; content: number };
  /** Which server tool: a web search (default), a page fetch or code execution. */
  kind?: "search" | "fetch" | "code";
}

const callId = (id: unknown) => (typeof id === "string" && id ? { id } : {});

/** The server tool a Messages `server_tool_use` / result block belongs to. */
function toolKind(name: unknown): SearchProgress["kind"] | undefined {
  if (name === "web_search" || name === "web_search_tool_result")
    return "search";
  if (name === "web_fetch" || name === "web_fetch_tool_result") return "fetch";
  if (
    typeof name === "string" &&
    (name.includes("code_execution") ||
      name.endsWith("code_execution_tool_result"))
  )
    return "code";
  return undefined;
}

export interface CompletionUsage {
  promptTokens?: number;
  completionTokens?: number;
  cachedTokens?: number;
  ttftMs?: number;
  /** The engine's own clock of the writing alone, over every round of the reply. */
  decodeMs?: number;
  decodeTokens?: number;
  /** x_yunshu.speculative: speculative decoding as the engine ran it. */
  spec?: {
    mode: string;
    rounds?: number;
    acceptanceRate?: number;
  };
}

/** One chosen token with its log-probability and the engine's runner-up candidates. */
export interface TokenLogprob {
  token: string;
  logprob: number;
  alternatives?: { token: string; logprob: number }[];
}

export interface CompletionDelta {
  content?: string;
  /** OpenAI `choices[0].logprobs.content`: the tokens this chunk added. */
  tokens?: TokenLogprob[];
  reasoning?: string;
  finishReason?: string;
  usage?: CompletionUsage;
  search?: SearchProgress;
  /** A spoken reply's next piece of sound, base64 PCM16. */
  audio?: string;
  /** A picture being drawn, or drawn. */
  image?: GeneratedImage;
  /** An MCP tool call, or a request to approve one. */
  mcp?: McpEvent;
  /** Responses: a finished output item, to send back when an approval is answered. */
  mcpItem?: unknown;
  /** Pages cited by the reply (added as the server reports them). */
  sources?: WebSource[];
}

const finiteNumber = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;

/**
 * `choices[0].logprobs.content` of a chat chunk: every entry needs a string token and a finite
 * logprob, anything else is dropped (a malformed row never becomes a 0% token).
 */
export function parseLogprobs(logprobs: unknown): TokenLogprob[] {
  const content =
    logprobs && typeof logprobs === "object"
      ? (logprobs as Record<string, unknown>).content
      : undefined;
  if (!Array.isArray(content)) return [];
  const out: TokenLogprob[] = [];
  for (const entry of content) {
    if (!entry || typeof entry !== "object") continue;
    const e = entry as Record<string, unknown>;
    // 0 is a real log-probability (the token was certain)
    if (typeof e.token !== "string" || finiteNumber(e.logprob) === undefined)
      continue;
    const tops = Array.isArray(e.top_logprobs)
      ? e.top_logprobs.flatMap((a): { token: string; logprob: number }[] => {
          const r = a as Record<string, unknown> | null;
          return r &&
            typeof r.token === "string" &&
            finiteNumber(r.logprob) !== undefined
            ? [{ token: r.token, logprob: r.logprob as number }]
            : [];
        })
      : [];
    out.push({
      token: e.token,
      logprob: e.logprob as number,
      ...(tops.length ? { alternatives: tops } : {}),
    });
  }
  return out;
}

/** Read OpenAI `usage` (plus optional x_yunshu extras) from a stream chunk. */
export function parseUsage(
  record: Record<string, unknown>,
): CompletionUsage | undefined {
  const usage =
    record.usage && typeof record.usage === "object"
      ? (record.usage as Record<string, unknown>)
      : undefined;
  const extra =
    record.x_yunshu && typeof record.x_yunshu === "object"
      ? (record.x_yunshu as Record<string, unknown>)
      : undefined;
  if (!usage && !extra) return undefined;
  const details =
    usage?.prompt_tokens_details &&
    typeof usage.prompt_tokens_details === "object"
      ? (usage.prompt_tokens_details as Record<string, unknown>)
      : undefined;
  const out: CompletionUsage = {};
  const promptTokens = finiteNumber(usage?.prompt_tokens);
  const completionTokens = finiteNumber(usage?.completion_tokens);
  const cachedTokens =
    finiteNumber(details?.cached_tokens) ?? finiteNumber(extra?.cached_tokens);
  const ttftMs = finiteNumber(extra?.ttft_ms);
  if (promptTokens !== undefined) out.promptTokens = promptTokens;
  if (completionTokens !== undefined) out.completionTokens = completionTokens;
  if (cachedTokens !== undefined) out.cachedTokens = cachedTokens;
  if (ttftMs !== undefined) out.ttftMs = ttftMs;
  const decodeMs = finiteNumber(extra?.decode_ms),
    decodeTokens = finiteNumber(extra?.decode_tokens);
  if (decodeMs && decodeTokens) {
    out.decodeMs = decodeMs;
    out.decodeTokens = decodeTokens;
  }
  const spec =
    extra?.speculative && typeof extra.speculative === "object"
      ? (extra.speculative as Record<string, unknown>)
      : undefined;
  if (spec && typeof spec.mode === "string") {
    out.spec = { mode: spec.mode };
    const rounds = finiteNumber(spec.rounds),
      rate = finiteNumber(spec.acceptance_rate);
    if (rounds !== undefined) out.spec.rounds = rounds;
    if (rate !== undefined) out.spec.acceptanceRate = rate;
  }
  return Object.keys(out).length ? out : undefined;
}

/** The three wire formats the engine serves. */
export type Dialect = "chat" | "responses" | "messages";

export const DIALECT_PATH: Record<Dialect, string> = {
  chat: "/chat/completions",
  responses: "/responses",
  messages: "/messages",
};

/** Normalize a server URL or API base URL to the endpoint of one dialect. */
export function endpointUrl(
  baseUrl: string,
  dialect: Dialect = "chat",
): string {
  let url: URL;
  try {
    url = new URL(baseUrl.trim());
  } catch {
    throw new Error("Invalid API base URL.");
  }

  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error("API base URL must use http or https.");
  }
  if (url.username || url.password) {
    throw new Error("API base URL must not contain credentials.");
  }
  if (url.search || url.hash) {
    throw new Error(
      "API base URL must not contain a query string or fragment.",
    );
  }

  let path = url.pathname.replace(/\/+$/, "");
  for (const suffix of Object.values(DIALECT_PATH)) {
    if (path.endsWith(suffix)) {
      path = path.slice(0, -suffix.length);
      break;
    }
  }
  const apiPath = path.endsWith("/v1") ? path : `${path}/v1`;
  url.pathname = `${apiPath}${DIALECT_PATH[dialect]}`;
  return url.toString();
}

const IMAGE_DATA_URL = /^data:([^;,]+);base64,(.*)$/s;

/** A Messages `document` block for a file part: a PDF travels as base64, a text file as its text. */
export function documentBlock(file: {
  filename: string;
  file_data: string;
}): Record<string, unknown> {
  const match = IMAGE_DATA_URL.exec(file.file_data);
  const media = match?.[1] ?? "application/pdf";
  const data = match?.[2] ?? "";
  if (media === "application/pdf")
    return {
      type: "document",
      title: file.filename,
      source: { type: "base64", media_type: media, data },
    };
  const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
  return {
    type: "document",
    title: file.filename,
    source: {
      type: "text",
      media_type: "text/plain",
      data: new TextDecoder().decode(bytes),
    },
  };
}

/** The set sampling parameters: the same names in all three dialects. */
const sampling = (body: CompletionBody) =>
  Object.fromEntries(
    (["top_p", "top_k", "min_p", "repetition_penalty", "seed"] as const)
      .filter((key) => body[key] !== undefined)
      .map((key) => [key, body[key]]),
  );

/** The JSON body one dialect expects for a chat-shaped request. */
export function buildPayload(
  dialect: Dialect,
  body: CompletionBody,
): Record<string, unknown> {
  const {
    webSearch,
    webFetch,
    codeInterpreter,
    imageGeneration,
    mcp,
    mcpReplay,
    toolChoice,
    mcpTools,
    speak,
    ...rest
  } = body;
  const plain = {
    ...rest,
    messages: rest.messages.map(({ items: _, ...m }) => m),
  };
  if (dialect === "chat" && speak)
    return {
      ...plain,
      stream: true,
      modalities: ["text", "audio"],
      audio: { voice: speak.voice, format: "pcm16" },
    };
  if (dialect === "chat")
    return {
      ...plain,
      stream: true,
      ...(webSearch ? { web_search_options: {} } : {}),
      ...(mcp?.length ? { mcp_servers: mcp } : {}),
    };
  const system = body.messages
    .filter((m) => m.role === "system")
    .map((m) => (typeof m.content === "string" ? m.content : ""))
    .filter(Boolean)
    .join("\n\n");
  const turns = body.messages.filter((m) => m.role !== "system");
  if (dialect === "responses") {
    return {
      model: body.model,
      ...(system ? { instructions: system } : {}),
      input: [
        ...turns.flatMap((m) => {
          const message = {
            role: m.role,
            content:
              typeof m.content === "string"
                ? m.content
                : m.content.map((part) =>
                    part.type === "text"
                      ? {
                          type:
                            m.role === "assistant"
                              ? "output_text"
                              : "input_text",
                          text: part.text,
                        }
                      : part.type === "input_audio"
                        ? part
                        : part.type === "video_url"
                          ? {
                              type: "input_video",
                              video_url: part.video_url.url,
                            }
                          : part.type === "file"
                            ? {
                                type: "input_file",
                                filename: part.file.filename,
                                file_data: part.file.file_data,
                              }
                            : {
                                type: "input_image",
                                image_url: part.image_url.url,
                              },
                  ),
          };
          // a reply that was only a picture has no words to send
          return m.items?.length
            ? [...m.items, ...(message.content ? [message] : [])]
            : [message];
        }),
        ...(mcpReplay ?? []),
      ],
      temperature: body.temperature,
      ...sampling(body),
      max_output_tokens: body.max_tokens,
      stream: true,
      ...(body.enable_thinking !== undefined
        ? { enable_thinking: body.enable_thinking }
        : {}),
      ...(body.reasoning_effort
        ? { reasoning: { effort: body.reasoning_effort } }
        : {}),
      ...(body.response_format
        ? { text: { format: { type: "json_object" } } }
        : {}),
      ...(webSearch || codeInterpreter || imageGeneration || mcp?.length
        ? {
            tools: [
              // the operator's auto_approve list runs; every other tool asks first
              ...(mcp ?? []).map((server_label) => ({
                type: "mcp",
                server_label,
                require_approval: "never",
                ...(mcpTools?.[server_label]
                  ? { allowed_tools: mcpTools[server_label] }
                  : {}),
              })),
              ...(webSearch ? [{ type: "web_search" }] : []),
              ...(imageGeneration
                ? [{ type: "image_generation", model: imageGeneration.model }]
                : []),
              ...(codeInterpreter
                ? [{ type: "code_interpreter", container: { type: "auto" } }]
                : []),
            ],
            ...(toolChoice ? { tool_choice: toolChoice } : {}),
          }
        : {}),
    };
  }
  // Messages requires max_tokens: with none set, ask for the most the console offers.
  const maxTokens = body.max_tokens ?? MESSAGES_DEFAULT_MAX_TOKENS;
  return {
    model: body.model,
    ...(system ? { system } : {}),
    messages: turns.map((m) => ({
      role: m.role,
      content:
        typeof m.content === "string"
          ? m.content
          : m.content.map((part) => {
              if (part.type === "text")
                return { type: "text", text: part.text };
              if (part.type === "file") return documentBlock(part.file);
              // Messages has no sound: the chat sends it through another format
              if (part.type === "input_audio")
                return { type: "text", text: "[sound not passed on]" };
              if (part.type === "video_url")
                return { type: "text", text: "[video not passed on]" };
              const match = IMAGE_DATA_URL.exec(part.image_url.url);
              return match
                ? {
                    type: "image",
                    source: {
                      type: "base64",
                      media_type: match[1],
                      data: match[2],
                    },
                  }
                : {
                    type: "image",
                    source: { type: "url", url: part.image_url.url },
                  };
            }),
    })),
    max_tokens: maxTokens,
    ...(mcp?.length
      ? { mcp_servers: mcp.map((name) => ({ type: "url", name })) }
      : {}),
    temperature: body.temperature,
    ...sampling(body),
    stream: true,
    ...(webSearch || webFetch || codeInterpreter
      ? {
          tools: [
            ...(webSearch
              ? [{ type: "web_search_20250305", name: "web_search" }]
              : []),
            ...(webFetch
              ? [{ type: "web_fetch_20250910", name: "web_fetch" }]
              : []),
            ...(codeInterpreter
              ? [{ type: "code_execution_20250522", name: "code_execution" }]
              : []),
          ],
          ...(toolChoice
            ? {
                tool_choice:
                  toolChoice === "required" ? { type: "any" } : toolChoice,
              }
            : {}),
        }
      : {}),
    // Messages has no JSON mode: response_format is not sent.
    ...(body.enable_thinking === undefined
      ? {}
      : body.enable_thinking
        ? {
            thinking: {
              type: "enabled",
              budget_tokens: Math.max(1, Math.floor(maxTokens / 2)),
            },
          }
        : { thinking: { type: "disabled" } }),
    ...(body.reasoning_effort
      ? {
          thinking: { type: "adaptive" },
          output_config: { effort: body.reasoning_effort },
        }
      : {}),
  };
}

const num = (v: unknown) => finiteNumber(v);
const obj = (v: unknown): Record<string, unknown> | undefined =>
  v && typeof v === "object" ? (v as Record<string, unknown>) : undefined;

function errorMessage(error: unknown, fallback: string): string {
  const e = obj(error);
  if (typeof e?.message === "string") return e.message;
  if (typeof error === "string") return error;
  return fallback;
}

/** A refusal that arrived in a stream, already in the person's words; `detail` keeps the engine's. */
export class Refused extends Error {
  readonly detail: string;
  constructor(said: string, detail: string) {
    super(said);
    this.name = "Refused";
    this.detail = detail;
  }
}

/** The engine's "no memory yet" refusal says how long to wait (`x_yunshu.retry_after_s`). */
export class MemoryBusy extends Error {
  readonly retryAfterS: number;
  constructor(message: string, retryAfterS: number) {
    super(message);
    this.retryAfterS = retryAfterS;
    this.name = "MemoryBusy";
  }
}

function busyAfter(error: unknown): number | undefined {
  const e = obj(error);
  const x = obj(e?.x_yunshu);
  if (e?.code !== "memory_busy" && x?.reason !== "memory_busy") return;
  const s = num(x?.retry_after_s);
  return s !== undefined && s > 0 ? s : undefined;
}

function streamError(error: unknown, fallback: string): Error {
  const message = `OpenAI stream error: ${errorMessage(error, fallback)}`;
  const said = refusalWords(error);
  if (said) return new Refused(said, message);
  const after = busyAfter(error);
  return after === undefined
    ? new Error(message)
    : new MemoryBusy(message, after);
}

/** A `url_citation` / `web_search_result_location` entry as a source (nothing without a link). */
export function citationSource(value: unknown): WebSource | undefined {
  const c = obj(value);
  const inner = obj(c?.url_citation) ?? c;
  const url = inner?.url;
  if (typeof url !== "string" || !url) return undefined;
  const title = inner?.title;
  const start = finiteNumber(inner?.start_index),
    end = finiteNumber(inner?.end_index);
  return {
    url,
    title: typeof title === "string" && title ? title : url,
    ...(start !== undefined && end !== undefined ? { start, end } : {}),
  };
}

/** What one use of the search tool is about: the words searched for, or the page it opened. */
const searchedFor = (query: unknown, url: unknown) =>
  typeof query === "string" && query
    ? { query }
    : typeof url === "string" && url
      ? { query: url, kind: "fetch" as const }
      : {};

/** The web search progress a chat chunk carries (`x_yunshu.web_search`) and the sources of its `annotations`. */
export function chatSearchDelta(
  record: Record<string, unknown>,
  delta: Record<string, unknown> | undefined,
): CompletionDelta | undefined {
  const out: CompletionDelta = {};
  const mcp = obj(record.x_yunshu)?.mcp;
  if (Array.isArray(mcp)) {
    const events = mcp.flatMap((item) => {
      const e = mcpItemEvent(item);
      return e ? [e] : [];
    });
    if (events.length) out.mcp = events[events.length - 1];
  }
  const ws = obj(obj(record.x_yunshu)?.web_search);
  if (
    ws &&
    (ws.status === "searching" ||
      ws.status === "completed" ||
      ws.status === "failed")
  )
    out.search = {
      status: ws.status,
      ...callId(ws.id),
      ...searchedFor(ws.query, ws.url),
    };
  if (Array.isArray(delta?.annotations)) {
    const sources = delta.annotations.flatMap((a) => {
      const s = citationSource(a);
      return s ? [s] : [];
    });
    if (sources.length) out.sources = sources;
  }
  return Object.keys(out).length ? out : undefined;
}

/** An `image_generation_call` item: running when it appears, then done with its picture, or failed. */
export function imageEvent(
  item: Record<string, unknown> | undefined,
  done: boolean,
): GeneratedImage | undefined {
  if (item?.type !== "image_generation_call" || typeof item.id !== "string")
    return;
  if (!done) return { id: item.id, status: "running" };
  const data = typeof item.result === "string" ? item.result : "";
  const why = obj(obj(item.x_yunshu)?.error)?.message;
  return {
    id: item.id,
    status: item.status === "completed" && data ? "done" : "failed",
    ...(typeof item.revised_prompt === "string"
      ? { prompt: item.revised_prompt }
      : {}),
    ...(typeof item.size === "string" ? { size: item.size } : {}),
    ...(data ? { url: `data:image/png;base64,${data}` } : {}),
    ...(item.action === "edit" ? { edited: true } : {}),
    ...(typeof why === "string" && why ? { reason: why } : {}),
  };
}

/**
 * Read one Responses API event. Returns true on the terminal event.
 * Usage (and x_yunshu, which the engine nests inside usage) arrives with it.
 */
function handleResponsesEvent(
  type: string,
  record: Record<string, unknown>,
  onDelta: (delta: CompletionDelta) => void,
): boolean {
  if (type === "error" || type === "response.failed") {
    const response = obj(record.response);
    throw streamError(
      record.error ?? response?.error ?? record.message,
      JSON.stringify(record),
    );
  }
  if (type === "response.output_text.delta" && typeof record.delta === "string")
    onDelta({ content: record.delta });
  else if (
    type === "response.output_item.added" ||
    type === "response.output_item.done"
  ) {
    const item = obj(record.item);
    const picture = imageEvent(item, type === "response.output_item.done");
    if (picture) onDelta({ image: picture });
    const call = mcpItemEvent(item);
    if (call) onDelta({ mcp: call });
    if (type === "response.output_item.done" && item)
      onDelta({ mcpItem: item });
    if (item?.type === "code_interpreter_call")
      onDelta({
        search: {
          status:
            item.status === "completed"
              ? "completed"
              : item.status === "failed"
                ? "failed"
                : "searching",
          kind: "code",
          ...callId(item.id),
        },
      });
    if (item?.type === "web_search_call") {
      const action = obj(item.action);
      onDelta({
        search: {
          status:
            item.status === "completed"
              ? "completed"
              : item.status === "failed"
                ? "failed"
                : "searching",
          ...searchedFor(action?.query, action?.url),
          ...callId(item.id),
        },
      });
    }
  } else if (type === "response.output_text.annotation.added") {
    const source = citationSource(record.annotation);
    if (source) onDelta({ sources: [source] });
  } else if (
    (type === "response.reasoning_summary_text.delta" ||
      type === "response.reasoning_text.delta") &&
    typeof record.delta === "string"
  )
    onDelta({ reasoning: record.delta });
  if (type !== "response.completed" && type !== "response.incomplete")
    return false;
  const response = obj(record.response) ?? {};
  const usage = obj(response.usage);
  if (usage) {
    const details = obj(usage.input_tokens_details);
    const parsed = parseUsage({
      usage: {
        prompt_tokens: usage.input_tokens,
        completion_tokens: usage.output_tokens,
        prompt_tokens_details: details,
      },
      x_yunshu: usage.x_yunshu ?? response.x_yunshu,
    });
    if (parsed) onDelta({ usage: parsed });
  }
  const reason = obj(response.incomplete_details)?.reason;
  onDelta({
    finishReason:
      type === "response.incomplete"
        ? reason === "max_output_tokens"
          ? "length"
          : typeof reason === "string"
            ? reason
            : "incomplete"
        : "stop",
  });
  return true;
}

/** What the Messages reader carries between events: usage from `message_start`, the web search input being streamed. */
export interface MessagesState {
  input: number;
  cached: number;
  /** Partial JSON of a `web_search` server tool call, by content block index. */
  searches?: Map<
    number,
    {
      id?: string;
      raw: string;
      input?: Record<string, unknown>;
      kind: NonNullable<SearchProgress["kind"]>;
    }
  >;
  /** MCP calls whose input is being streamed, by content block index. */
  mcp?: Map<number, { id: string; raw: string }>;
}

/** Read one Anthropic Messages stream event. Returns true on `message_stop`. */
function handleMessagesEvent(
  type: string,
  record: Record<string, unknown>,
  state: MessagesState,
  onDelta: (delta: CompletionDelta) => void,
): boolean {
  if (type === "error") throw streamError(record.error, JSON.stringify(record));
  if (type === "message_start") {
    const usage = obj(obj(record.message)?.usage);
    const cached = num(usage?.cache_read_input_tokens) ?? 0;
    // Anthropic's input_tokens excludes cache reads and writes; the prompt is the sum.
    state.input =
      (num(usage?.input_tokens) ?? 0) +
      cached +
      (num(usage?.cache_creation_input_tokens) ?? 0);
    state.cached = cached;
    return false;
  }
  if (type === "content_block_start") {
    const block = obj(record.content_block);
    if (block?.type === "mcp_tool_use" && typeof block.id === "string") {
      (state.mcp ??= new Map()).set(num(record.index) ?? -1, {
        id: block.id,
        raw: "",
      });
      onDelta({
        mcp: {
          type: "call",
          id: block.id,
          server:
            typeof block.server_name === "string"
              ? block.server_name
              : undefined,
          name: typeof block.name === "string" ? block.name : undefined,
          status: "running",
        },
      });
      return false;
    }
    if (
      block?.type === "mcp_tool_result" &&
      typeof block.tool_use_id === "string"
    ) {
      onDelta({
        mcp: {
          type: "call",
          id: block.tool_use_id,
          status: block.is_error === true ? "failed" : "done",
          output: contentText(block.content),
        },
      });
      return false;
    }
    const kind = toolKind(
      block?.type === "server_tool_use" ? block.name : block?.type,
    );
    if (block?.type === "server_tool_use" && kind) {
      (state.searches ??= new Map()).set(num(record.index) ?? -1, {
        raw: "",
        input: obj(block.input),
        kind,
        ...callId(block.id),
      });
      onDelta({
        search: { status: "searching", kind, ...callId(block.id) },
      });
    } else if (
      typeof block?.type === "string" &&
      block.type.endsWith("_tool_result") &&
      kind
    ) {
      const content = block.content;
      const failed = String(obj(content)?.type ?? "").endsWith("_error");
      onDelta({
        search: {
          status: failed ? "failed" : "completed",
          kind,
          ...callId(block.tool_use_id),
          ...(Array.isArray(content) ? { count: content.length } : {}),
        },
      });
    }
    return false;
  }
  if (type === "content_block_stop") {
    const index = num(record.index) ?? -1;
    const call = state.mcp?.get(index);
    if (call) {
      state.mcp?.delete(index);
      if (call.raw)
        onDelta({ mcp: { type: "call", id: call.id, args: call.raw } });
    }
    const pending = state.searches?.get(index);
    if (pending !== undefined) {
      state.searches?.delete(index);
      let query: unknown;
      try {
        const input = pending.raw
          ? obj(JSON.parse(pending.raw))
          : pending.input;
        query = input?.query ?? input?.url;
      } catch {
        query = undefined;
      }
      if (typeof query === "string" && query)
        onDelta({
          search: {
            status: "searching",
            query,
            kind: pending.kind,
            ...callId(pending.id),
          },
        });
    }
    return false;
  }
  if (type === "content_block_delta") {
    const delta = obj(record.delta);
    const index = num(record.index) ?? -1;
    if (delta?.type === "input_json_delta" && state.mcp?.has(index))
      state.mcp.get(index)!.raw += String(delta.partial_json ?? "");
    else if (
      delta?.type === "input_json_delta" &&
      typeof delta.partial_json === "string" &&
      state.searches?.has(index)
    )
      state.searches.get(index)!.raw += delta.partial_json;
    else if (delta?.type === "citations_delta") {
      const source = citationSource(delta.citation);
      if (source) onDelta({ sources: [source] });
    } else if (delta?.type === "text_delta" && typeof delta.text === "string")
      onDelta({ content: delta.text });
    else if (
      delta?.type === "thinking_delta" &&
      typeof delta.thinking === "string"
    )
      onDelta({ reasoning: delta.thinking });
    return false;
  }
  if (type === "message_delta") {
    const usage = obj(record.usage);
    const stop = obj(record.delta)?.stop_reason;
    const out = num(usage?.output_tokens);
    const parsed = parseUsage({
      usage: {
        prompt_tokens: state.input || undefined,
        completion_tokens: out,
        prompt_tokens_details: state.cached
          ? { cached_tokens: state.cached }
          : undefined,
      },
      x_yunshu: usage?.x_yunshu ?? record.x_yunshu,
    });
    if (parsed) onDelta({ usage: parsed });
    if (typeof stop === "string")
      onDelta({ finishReason: stop === "max_tokens" ? "length" : "stop" });
    return false;
  }
  return type === "message_stop";
}

function abortReason(signal: AbortSignal): Error {
  if (signal.reason instanceof Error) return signal.reason;
  return new DOMException("The operation was aborted.", "AbortError");
}

function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) throw abortReason(signal);
}

/** HTTP failure with a localised `message`; the backend's own text stays in `detail`. */
const SAYS_WHY = new Set([403, 404, 413, 429, 503, 507]);

export class StreamHttpError extends Error {
  readonly status: number;
  readonly detail: string;
  constructor(
    status: number,
    statusText: string,
    detail: string,
    retryAfterS: number | null = null,
    /** The refusal in the person's words, where the engine names what it refused. */
    said: string | null = null,
  ) {
    // A refusal says why in the server's words; a fault (500) keeps them behind the details.
    super(
      [
        // a chat request's 404 is a missing model, not an old engine
        said ??
          (status === 404 && detail
            ? t("errors.status.missing")
            : statusMessage(status)),
        !said && SAYS_WHY.has(status) ? detail : "",
        retryAfterS ? t("errors.status.retryAfter", { s: retryAfterS }) : "",
      ]
        .filter(Boolean)
        .join(" "),
    );
    this.name = "StreamHttpError";
    this.status = status;
    this.detail = [
      `HTTP ${status}${statusText ? ` ${statusText}` : ""}`,
      detail,
    ]
      .filter(Boolean)
      .join("\n");
  }
}

/** Short localised text plus optional raw details for any failure of a stream. */
export function describeStreamError(error: unknown): {
  message: string;
  detail?: string;
} {
  if (error instanceof StreamHttpError || error instanceof Refused)
    return { message: error.message, detail: error.detail };
  if (error instanceof TypeError)
    return { message: failureMessage("network"), detail: error.message };
  if (error instanceof DOMException && error.name === "TimeoutError")
    return { message: failureMessage("timeout"), detail: error.message };
  if (error instanceof Error)
    return { message: t("errors.stream.interrupted"), detail: error.message };
  return { message: t("errors.stream.failed") };
}

async function httpError(response: Response): Promise<Error> {
  let detail = "";
  let busy: number | undefined;
  let said: string | null = null;
  try {
    const text = await response.text();
    if (text) {
      try {
        const payload: unknown = JSON.parse(text);
        if (payload && typeof payload === "object") {
          const record = payload as Record<string, unknown>;
          const error = record.error;
          busy = busyAfter(error);
          said = refusalWords(error);
          if (typeof error === "string") detail = error;
          else if (
            error &&
            typeof error === "object" &&
            typeof (error as Record<string, unknown>).message === "string"
          ) {
            detail = (error as Record<string, unknown>).message as string;
          } else if (typeof record.detail === "string") detail = record.detail;
          else if (typeof record.message === "string") detail = record.message;
        }
      } catch {
        detail = text.trim();
      }
    }
  } catch {
    // The status and statusText still provide a useful error if the body is unreadable.
  }

  if (busy !== undefined) return new MemoryBusy(detail, busy);
  const retryAfter = Number(response.headers.get("retry-after"));
  return new StreamHttpError(
    response.status,
    response.statusText,
    detail,
    Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : null,
    said,
  );
}

/**
 * Stream OpenAI-compatible chat completions and forward content/reasoning deltas.
 * The supplied AbortSignal owns both the request and the response reader.
 */
export async function streamCompletion(
  connection: StreamConnection,
  body: CompletionBody,
  onDelta: (delta: CompletionDelta) => void,
  signal: AbortSignal,
  dialect: Dialect = "chat",
  /** Sent as `X-Request-ID`, so the caller can cancel this generation server-side. */
  requestId: string | undefined = randomId(),
): Promise<void> {
  throwIfAborted(signal);

  const headers = new Headers({
    Accept: "text/event-stream",
    "Content-Type": "application/json",
  });
  if (connection.token.trim())
    headers.set("Authorization", `Bearer ${connection.token}`);
  if (requestId) headers.set("X-Request-ID", requestId);

  const response = await fetch(endpointUrl(connection.baseUrl, dialect), {
    method: "POST",
    headers,
    body: JSON.stringify(buildPayload(dialect, body)),
    signal,
  });
  throwIfAborted(signal);
  if (!response.ok) throw await httpError(response);
  if (!response.body)
    throw new Error("OpenAI API response did not include a stream body.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let dataLines: string[] = [];
  let eventType = "";
  let receivedDone = false;
  const messagesState: MessagesState = { input: 0, cached: 0 };

  const dispatchEvent = () => {
    const data = dataLines.join("\n");
    dataLines = [];
    const type = eventType;
    eventType = "";
    if (!data) return;
    if (data.trim() === "[DONE]") {
      receivedDone = true;
      return;
    }

    let payload: unknown;
    try {
      payload = JSON.parse(data);
    } catch {
      const message =
        type === "error" ? data : `Invalid JSON in OpenAI stream: ${data}`;
      throw new Error(message);
    }

    if (type === "error") {
      const record = obj(payload);
      throw streamError(record?.error ?? record?.message, data);
    }

    if (!payload || typeof payload !== "object") return;
    const record = payload as Record<string, unknown>;
    if (dialect !== "chat") {
      const kind = typeof record.type === "string" ? record.type : type;
      const finished =
        dialect === "responses"
          ? handleResponsesEvent(kind, record, onDelta)
          : handleMessagesEvent(kind, record, messagesState, onDelta);
      if (finished) receivedDone = true;
      return;
    }
    if (record.error != null)
      throw streamError(record.error, JSON.stringify(record.error));

    const usage = parseUsage(record);
    if (usage) onDelta({ usage });

    const choices = record.choices;
    if (
      !Array.isArray(choices) ||
      !choices.length ||
      !choices[0] ||
      typeof choices[0] !== "object"
    )
      return;
    const choice = choices[0] as Record<string, unknown>;
    if (typeof choice.finish_reason === "string")
      onDelta({ finishReason: choice.finish_reason });
    const tokens = parseLogprobs(choice.logprobs);
    if (tokens.length) onDelta({ tokens });
    const delta = choice.delta;
    if (!delta || typeof delta !== "object") {
      const web = chatSearchDelta(record, undefined);
      if (web) onDelta(web);
      return;
    }
    const deltaRecord = delta as Record<string, unknown>;
    const web = chatSearchDelta(record, deltaRecord);
    if (web) onDelta(web);
    const sound = obj(deltaRecord.audio)?.data;
    if (typeof sound === "string") onDelta({ audio: sound });
    const content =
      typeof deltaRecord.content === "string" ? deltaRecord.content : undefined;
    const reasoningValue =
      deltaRecord.reasoning_content ?? deltaRecord.reasoning;
    const reasoning =
      typeof reasoningValue === "string" ? reasoningValue : undefined;
    if (content !== undefined || reasoning !== undefined) {
      const chunk: CompletionDelta = {};
      if (content !== undefined) chunk.content = content;
      if (reasoning !== undefined) chunk.reasoning = reasoning;
      onDelta(chunk);
    }
  };

  const processLine = (line: string) => {
    if (receivedDone) return;
    if (line === "") {
      dispatchEvent();
      return;
    }
    if (line.startsWith(":")) return;

    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "data") dataLines.push(value);
    else if (field === "event") eventType = value;
  };

  const cancelOnAbort = () => {
    void reader.cancel(signal.reason).catch(() => {});
  };
  signal.addEventListener("abort", cancelOnAbort, { once: true });
  try {
    while (!receivedDone) {
      throwIfAborted(signal);
      const { value, done } = await readTurn(reader);
      throwIfAborted(signal);
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      let newline = buffer.indexOf("\n");
      while (newline !== -1) {
        let line = buffer.slice(0, newline);
        if (line.endsWith("\r")) line = line.slice(0, -1);
        processLine(line);
        buffer = buffer.slice(newline + 1);
        if (receivedDone) break;
        newline = buffer.indexOf("\n");
      }
    }

    buffer += decoder.decode();
    if (!receivedDone && buffer.length) {
      processLine(buffer.endsWith("\r") ? buffer.slice(0, -1) : buffer);
    }
    if (!receivedDone) dispatchEvent();
    throwIfAborted(signal);
    if (!receivedDone)
      throw new Error(
        dialect === "chat"
          ? "OpenAI stream ended before the [DONE] event."
          : dialect === "responses"
            ? "OpenAI stream ended before the response.completed event."
            : "OpenAI stream ended before the message_stop event.",
      );
  } finally {
    signal.removeEventListener("abort", cancelOnAbort);
    // A finished stream is read to its end: cancelling it right after the done event aborted a
    // request that had succeeded (the browser and the engine both saw a client cancel). Only an
    // abort, an error or a server that keeps the body open past the done event is cancelled.
    if (!(receivedDone && !signal.aborted && (await drained(reader))))
      await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

const DRAIN_MS = 1000;

/** Reads what is left of a finished stream; false if it does not end within DRAIN_MS. */
async function drained(
  reader: ReadableStreamDefaultReader<Uint8Array>,
): Promise<boolean> {
  const deadline = Date.now() + DRAIN_MS;
  try {
    for (;;) {
      const left = deadline - Date.now();
      if (left <= 0) return false;
      let timer: ReturnType<typeof setTimeout> | undefined;
      const step = await Promise.race([
        reader.read(),
        new Promise<"late">((resolve) => {
          timer = setTimeout(() => resolve("late"), left);
        }),
      ]).finally(() => clearTimeout(timer));
      if (step === "late") return false;
      if (step.done) return true;
    }
  } catch {
    return false;
  }
}
