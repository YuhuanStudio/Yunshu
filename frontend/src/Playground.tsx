import { useSiteIcons } from "./icon-connection";
import { lazyPart } from "./lazy-page";
import { createDeltaBatcher } from "./delta-batch.ts";
import {
  memo,
  Suspense,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  CustomSelect,
  toast,
  StatusIndicator,
  Button,
  Card,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  IconButton,
  ListItem,
  Field,
  Input,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
  Slider,
  Switch,
  Textarea,
  Sheet,
  confirm,
} from "@yuhuanowo/yunui";
import {
  ChatEmptyState,
  ChatHeader,
  ChatMessage,
  GenerationStats,
} from "@yuhuanowo/yunui/chat";
import { BrandMark } from "./BrandMark";
import { pairText } from "./pair-text.ts";
import {
  AgentChat,
  type AgentCompareColumn,
  type AgentChatEntry,
  type AgentChatMessage,
  type AgentChatStatus,
  type AgentReplyPart,
  type AgentReplyProps,
  type AgentTimelineEntry,
} from "@yuhuanowo/yunui/ai";
import {
  ChatAttachment,
  ChatAttachmentList,
  type ChatComposerProps,
  type ChatComposerTool,
  ReplyNotice,
} from "@yuhuanowo/yunui/chat";
import {
  PageHeader,
  probability,
  summarizeConfidence,
  SettingsGroup,
} from "@yuhuanowo/yunui/patterns";
import {
  ChevronDown,
  SlidersHorizontal,
  ImagePlus,
  FileText,
  Globe,
  Download,
  Terminal,
  X,
  BookMarked,
  Columns2,
  History,
  SquarePen,
  Trash2,
  ScanText,
  Wrench,
  Code2,
  Copy,
  MoreHorizontal,
  RefreshCw,
} from "lucide-react";
import type {
  CompletionBody,
  Dialect,
  SearchProgress,
  TokenLogprob,
  WebSource,
} from "./stream";
import {
  DOCUMENT_ACCEPT,
  DOCUMENT_MAX_BYTES,
  documentMime,
  withMime,
} from "./playground-files";
import { mergeSearch, mergeSources, sourceHost } from "./web-search";
import { mergeMcp } from "./mcp-events.ts";
import type { McpCall } from "./mcp-entries";
import { loadMcpEntries, mcpEntries } from "./mcp-lazy";
import { useMcpConnectors } from "./use-mcp-connectors";
import { composerModelItems, selectModelOptions } from "./chat/model-items";
import { ErrorNote } from "./error-note";
import { DIALECT_LABEL, UNDO_WINDOW_MS } from "./playground-ui-state";

const UNDO_TOAST_ID = "playground-undo";
import type { CodeLanguage } from "./playground-code";
import { cancelRequest, loadModel, type Connection } from "./api";
import {
  modelLabel,
  LocalModelIcon,
  fixed,
  number,
  sizeGb,
  supportsChat,
  useMinWidth,
  type Engine,
} from "./ui";
import { isCalm } from "./outage-view.ts";
import { compareOutputs, runStats, type RunTiming } from "./playground-metrics";
import { ocrCapable } from "./ocr-capable";
import type { LibrarySync } from "./library-sync";
import {
  newId,
  sentHistory,
  upsertHistory,
  MAX_BRANCHES,
  BUILTIN_PRESETS,
  type HistoryBranch,
  type HistoryMessage,
  type HistoryEntry,
  type Library,
  type Preset,
} from "./playground-library.ts";
import { readDefault } from "./playground-defaults.ts";
import { wireSampling, type Sampling } from "./playground-sampling.ts";
import { formatTokens, usageLabels, usageOf } from "./usage.ts";
import { useRecorder } from "./use-recorder.ts";
import { useComposerExtras } from "./use-composer-extras.ts";
import { microphoneAvailable } from "./secure-context.ts";
import { t, tr, useLocale } from "./i18n/index.ts";
import { useRouteAction } from "./useRouteAction";
import { ENTITY_CELL, NUM_CELL, TABLE_CLASS } from "./table-parts";
import { copyText, randomId } from "./secure-context.ts";
const CodeBlock = lazyPart(() =>
  import("@yuhuanowo/yunui/code").then((m) => ({ default: m.CodeBlock })),
);
const Markdown = lazyPart(() => import("./chat/AnswerMarkdown"));
const PlaygroundCodeDialog = lazyPart(() =>
  import("./PlaygroundCodeDialog").then((m) => ({
    default: m.PlaygroundCodeDialog,
  })),
);
const PlaygroundPicture = lazyPart(() =>
  import("./PlaygroundDrawers").then((m) => ({ default: m.PlaygroundPicture })),
);
const PlaygroundPanel = lazyPart(() => import("./PlaygroundPanel"));
const ContextMeter = lazyPart(() =>
  import("@yuhuanowo/yunui/ai").then((m) => ({ default: m.ContextMeter })),
);
const UsageDialog = lazyPart(() =>
  import("@yuhuanowo/yunui/ai").then((m) => ({ default: m.UsageDialog })),
);
const PlaygroundHistory = lazyPart(() => import("./PlaygroundHistory"));
const PlaygroundSettingsSheet = lazyPart(() =>
  import("./PlaygroundDrawers").then((m) => ({
    default: m.PlaygroundSettingsSheet,
  })),
);
// Compare mode is a file of its own, and it and the attach drawers load when they are first drawn.
const compareParts = () => import("./PlaygroundCompare");
const CompareTranscript = lazyPart(() =>
  compareParts().then((m) => ({ default: m.CompareTranscript })),
);
const CompareHeader = lazyPart(() =>
  compareParts().then((m) => ({ default: m.CompareHeader })),
);
const CompareSampling = lazyPart(() =>
  compareParts().then((m) => ({ default: m.CompareSampling })),
);
export type Run = {
  content: string;
  reasoning?: string;
  model: string;
  temperature: number;
  incomplete?: boolean;
  finishReason?: string;
  timing?: RunTiming;
  /** Per-token probabilities, when logprobs were requested and the engine returned them. */
  tokens?: TokenLogprob[];
  /** True when this reply was asked for logprobs, so a missing answer can be said out loud. */
  wantedLogprobs?: boolean;
  /** The reply was asked for as a JSON object (JSON mode): it is shown as a tree once finished. */
  structured?: boolean;
  /** Server-side web searches this reply ran (Web search switch), and the pages it cites. */
  searches?: SearchProgress[];
  sources?: WebSource[];
  /** MCP tool calls, and the Responses items to send back when an approval is answered. */
  mcp?: McpCall[];
  mcpItems?: unknown[];
};
type Message = Run & {
  id: string;
  role: "user" | "assistant";
  /** When the prompt was sent (epoch ms). */
  at?: number;
  /** Images and documents (PDF, text) sent with the prompt, in the order they were added (data URLs). */
  files?: Attached[];
};
type Attached = { kind: "image" | "doc"; name: string; url: string };
/** More than this many files on one prompt is a mistake, and each is a data URL held in memory. */
const MAX_FILES = 8;
const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"];
type Mode = "chat" | "compare";
/**
 * The versions of one place in the conversation: every list entry is the whole conversation from that place on
 * (an edited prompt with its replies, or a regenerated reply). `at` is the one on screen; its entry is stale until it
 * is switched away from, so the live `messages` stay the single source of truth.
 */
type Branch = { list: Message[][]; at: number };
/** One run per compare column (2 to 4), in column order. */
export type Pair = readonly (Run | null)[];

export type ToolAction = {
  icon: ReactNode;
  label: string;
  onClick: () => void;
  disabled?: boolean;
  title?: string;
};
const seconds = (ms: number) => `${number(ms / 1000, 2)} s`;
/** Speculative decoding as reported by the engine: mode, tokens committed per
 *  verify round and draft acceptance. Only what x_yunshu.speculative carries. */
function specLabel(
  spec: { mode: string; rounds?: number; acceptanceRate?: number },
  tokens: number | undefined,
) {
  const mode = spec.mode.toUpperCase();
  const perRound =
    spec.rounds && tokens
      ? t("playground.stat.perRound", { n: number(tokens / spec.rounds, 2) })
      : "";
  const rate =
    spec.acceptanceRate != null
      ? t("playground.stat.acceptance", {
          n: number(spec.acceptanceRate * 100, 0),
        })
      : "";
  return `${mode}${perRound}${rate}`;
}

/** A reply's numbers for the header line beside the model name (live while `now` ticks, final once `endAt` is set):
 *  YunUI's inline GenerationStats; the tooltip carries the exact numbers and the speculative mode. */
function ReplyStats({
  run,
  now,
  brief = false,
}: {
  run: Run;
  now: number;
  /** A phone's transcript: one quiet button, every figure in its detail. A compare column is there for the figures. */
  brief?: boolean;
}) {
  const phone = !useMinWidth(640);
  if (!run.timing) return null;
  const s = runStats(run.timing, now),
    live = run.timing.endAt === undefined,
    thinkMs =
      run.timing.thinkStart != null && run.timing.thinkEnd != null
        ? run.timing.thinkEnd - run.timing.thinkStart
        : undefined,
    sec = (ms: number, d = 2) => `${number(ms / 1000, d)} s`,
    details = [
      ...(thinkMs != null
        ? [{ label: t("playground.stat.thinkTime"), value: sec(thinkMs) }]
        : []),
      ...(s.promptTokens != null
        ? [
            {
              label: t("playground.stat.prompt"),
              value: number(s.promptTokens, 0),
            },
          ]
        : []),
      ...(s.cachedTokens != null
        ? [
            {
              label: t("playground.stat.cached"),
              value: s.promptTokens
                ? pairText(number(s.cachedTokens, 0), number(s.promptTokens, 0))
                : number(s.cachedTokens, 0),
            },
          ]
        : []),
      {
        label: t("playground.stat.completion"),
        value: `${s.estimated ? "~" : ""}${number(s.tokens, 0)}`,
      },
      ...(s.tokensPerSecond !== undefined
        ? [
            {
              label: t("playground.stat.speed"),
              value: `${fixed(s.tokensPerSecond, 2)} tok/s`,
            },
          ]
        : []),
      ...(s.ttftMs !== undefined
        ? [
            {
              label: t("playground.stat.ttft"),
              value: `${number(s.ttftMs, 0)} ms`,
            },
          ]
        : []),
      {
        label: t("playground.stat.total"),
        value: `${number(s.latencyMs, 0)} ms`,
      },
    ],
    spec = run.timing.usage?.spec
      ? specLabel(run.timing.usage.spec, s.tokens).replace(/^ · /, "")
      : undefined;
  return (
    <GenerationStats
      // a phone: one quiet button with every figure in its detail
      compact={brief && phone}
      variant="inline"
      live={live}
      tokens={s.tokens}
      estimated={s.estimated}
      tokensPerSecond={s.tokensPerSecond}
      ttftMs={s.ttftMs}
      latencyMs={s.latencyMs}
      promptTokens={s.promptTokens}
      thinkMs={thinkMs}
      waitingLabel={t("playground.stat.waitingFirst")}
      details={details}
      detailsNote={
        [spec, s.estimated ? t("playground.stat.estimated") : ""]
          .filter(Boolean)
          .join(" · ") || undefined
      }
      detailsLabel={t("playground.stat.details")}
      formatNumber={number}
      labels={{
        think: t("playground.stat.lThink"),
        in: t("playground.stat.lIn"),
        out: t("playground.stat.lOut"),
        ttft: t("playground.stat.lTtft"),
        seconds: t("playground.stat.lSeconds"),
      }}
    />
  );
}

// The library sheet is a dialog opened on demand: it loads in idle time and mounts at its first open.
const PlaygroundLibrary = lazyPart(() =>
  import("./PlaygroundLibrary").then((m) => ({ default: m.PlaygroundLibrary })),
);
// The tools tester is a dialog opened on demand: its schema validator and rounds loop load with it.
const ToolsTester = lazyPart(() =>
  import("./ToolsTester").then((m) => ({ default: m.ToolsTester })),
);
const OcrDialog = lazyPart(() =>
  import("./OcrDialog").then((m) => ({ default: m.OcrDialog })),
);
/** The token confidence view is YunUI's (AgentReply `confidence`); this is the one honest line for logprobs asked for and never returned. */
function ReplyConfidence({ run, streaming }: { run: Run; streaming: boolean }) {
  return !run.tokens?.length &&
    run.wantedLogprobs &&
    !streaming &&
    run.content ? (
    <p
      className="mt-2 text-xs text-muted-foreground"
      data-testid="conf-unavailable"
    >
      {t("playground.conf.unavailable")}
    </p>
  ) : null;
}

/** Labels for YunUI's token confidence view, in the console's words. */
function confidenceProps(
  tokens: TokenLogprob[],
): AgentReplyProps["confidence"] {
  const sum = summarizeConfidence(tokens);
  return {
    tokens: tokens.map((x) => ({
      token: x.token,
      logprob: x.logprob,
      alternatives: x.alternatives,
    })),
    labels: {
      title: t("playground.conf.title"),
      summary: t("playground.conf.summary", {
        count: number(sum.count, 0),
        mean: number((sum.meanProbability ?? 0) * 100, 0),
        below: number(sum.below50, 0),
      }),
      legend: {
        high: t("playground.conf.high"),
        medium: t("playground.conf.medium"),
        low: t("playground.conf.low"),
        veryLow: t("playground.conf.veryLow"),
      },
      describe: (tok) => {
        const alts = (tok.alternatives ?? [])
          .filter((a) => a.token !== tok.token)
          .slice(0, 3)
          .map((a) => `${a.token} ${number(probability(a.logprob) * 100, 0)}%`)
          .join(t("shell.footer.engine.listSep"));
        return (
          t("playground.conf.token", {
            token: tok.token.trim() || tok.token,
            pct: number(probability(tok.logprob) * 100, 0),
          }) + (alts ? t("playground.conf.alt", { alts }) : "")
        );
      },
      note: t("playground.conf.note"),
    },
  };
}

const toolDuration = (q: SearchProgress) =>
  q.startedAt != null && q.endedAt != null
    ? `${number(Math.max(0, q.endedAt - q.startedAt) / 1000, 1)}s`
    : undefined;
type ReplyPhase = {
  label: string;
  phase: "thinking" | "acting" | "responding" | "waiting" | "completed";
  active: boolean;
};
/** What the reply is doing now, in the words of the run-status badge (YunUI AgentRunStatus). */
function replyPhase(run: Run, streaming: boolean): ReplyPhase {
  const last = run.searches?.[run.searches.length - 1];
  const verb = (q: SearchProgress) =>
    q.kind === "fetch"
      ? t("playground.web.verbFetch")
      : q.kind === "code"
        ? t("playground.web.verbRun")
        : t("playground.web.verbSearch");
  if (!streaming)
    return {
      label: t("playground.web.statusDone"),
      phase: "completed",
      active: false,
    };
  if (last?.status === "searching")
    return {
      label: `${verb(last)} ${last.query ?? ""}`.trim(),
      phase: "acting",
      active: true,
    };
  if (!run.content && run.reasoning)
    return {
      label: t("playground.reply.thinkTitle"),
      phase: "thinking",
      active: true,
    };
  if (!run.content)
    return {
      label: t("playground.reply.waiting"),
      phase: "thinking",
      active: true,
    };
  return {
    label: t("playground.reply.responding"),
    phase: "responding",
    active: true,
  };
}
/** The run-status badge beside the model name: what the reply is doing, with the seconds it has waited. */
function replyStatus(
  run: Run,
  streaming: boolean,
  now?: number,
): AgentChatStatus | undefined {
  // Only while the reply runs: once it is done the stats on the name line say so, and a phone keeps them on that line.
  if (!streaming) return undefined;
  const p = replyPhase(run, streaming);
  return {
    label: p.label,
    phase: p.phase,
    active: p.active,
    elapsed:
      streaming && now != null && run.timing
        ? `${number(Math.max(0, now - run.timing.start) / 1000, 0)} s`
        : undefined,
  };
}
const renderAnswer = (run: Run): AgentReplyProps["renderContent"] =>
  function renderAnswerText(text, { streaming }) {
    return (
      <Suspense
        fallback={
          <div className="whitespace-pre-wrap text-sm leading-7">{text}</div>
        }
      >
        <Markdown streaming={streaming} sources={run.sources} content={text} />
      </Suspense>
    );
  };
type ToolAt = {
  entry: AgentTimelineEntry;
  offset?: { reasoning: number; content: number };
};
/** Map one reply's state onto YunUI's AgentReply: reasoning, one timeline of tool rows, the answer, its sources. */
/** The reply in the order it arrived: thinking, the calls it made and the words between them. */
function replyParts(
  run: Run,
  streaming: boolean,
  thinkingNow: boolean,
  thinkMs: number | undefined,
  tools: ToolAt[],
): AgentReplyPart[] {
  const parts: AgentReplyPart[] = [];
  const reasoning = run.reasoning ?? "";
  let r = 0,
    c = 0;
  const words = (toR: number, toC: number) => {
    const thought = reasoning.slice(r, toR);
    const last = toR >= reasoning.length;
    if (thought.trim())
      parts.push({
        id: `reasoning-${r}`,
        type: "reasoning",
        content: thought,
        streaming: thinkingNow && last,
        doneLabel:
          !thinkingNow && last && thinkMs != null
            ? t("playground.reply.thoughtFor", {
                s: number(thinkMs / 1000, 1),
              })
            : undefined,
        labels: { title: t("playground.reply.thinkTitle") },
      });
    const text = run.content.slice(c, toC);
    if (text)
      parts.push({
        id: `text-${c}`,
        type: "text",
        content: text,
        streaming: streaming && toC >= run.content.length,
      });
    r = Math.max(r, toR);
    c = Math.max(c, toC);
  };
  tools.forEach(({ entry, offset }, i) => {
    words(offset?.reasoning ?? reasoning.length, offset?.content ?? 0);
    const last = parts[parts.length - 1];
    if (last?.type === "tools") last.entries.push(entry);
    else
      parts.push({
        id: `tools-${i}`,
        type: "tools",
        entries: [entry],
        labels: {
          summary: ({ tools: n }) => t("playground.web.usedTools", { n }),
          running: t("playground.web.statusRunning"),
          completed: t("playground.web.statusDone"),
          error: t("playground.web.statusFailed"),
        },
      });
  });
  words(reasoning.length, run.content.length);
  return parts;
}
function replyProps(
  run: Run,
  streaming: boolean,
  siteIcon: (domain: string) => string | undefined,
): Omit<AgentReplyProps, "actions" | "className"> {
  const thinkingNow = streaming && !run.content;
  const thinkMs =
    run.timing?.thinkStart != null && run.timing.thinkEnd != null
      ? run.timing.thinkEnd - run.timing.thinkStart
      : undefined;
  const searched: AgentTimelineEntry[] = (run.searches ?? []).map((q, i) => ({
    kind: "tool" as const,
    id: `tool-${i}`,
    verb:
      q.kind === "fetch"
        ? t("playground.web.verbFetch")
        : q.kind === "code"
          ? t("playground.web.verbRun")
          : t("playground.web.verbSearch"),
    summary:
      q.kind === "code" ? t("playground.web.codeLabel") : (q.query ?? ""),
    status:
      q.status === "searching"
        ? ("running" as const)
        : q.status === "failed"
          ? ("error" as const)
          : ("done" as const),
    icon:
      q.kind === "code"
        ? ("terminal" as const)
        : q.kind === "fetch"
          ? ("globe" as const)
          : ("search" as const),
    ...(q.kind !== "code" && run.sources?.length && q.status !== "searching"
      ? { output: t("playground.web.results", { n: run.sources.length }) }
      : toolDuration(q)
        ? { output: toolDuration(q) }
        : {}),
  }));
  const tools: ToolAt[] = [
    ...searched.map((entry, i) => ({ entry, offset: run.searches![i].offset })),
    ...mcpEntries(run.mcp),
  ].sort(
    (a, b) =>
      (a.offset?.content ?? 0) - (b.offset?.content ?? 0) ||
      (a.offset?.reasoning ?? Infinity) - (b.offset?.reasoning ?? Infinity),
  );
  return {
    content: run.content,
    parts: replyParts(run, streaming, thinkingNow, thinkMs, tools),
    streaming,
    sources: run.sources?.map((src) => ({
      id: src.url,
      name: src.title,
      domain: sourceHost(src.url),
      href: src.url,
      image: siteIcon(sourceHost(src.url)),
    })),
    sourcesLabels: {
      summary: t("playground.web.sourceSummary", {
        n: run.sources?.length ?? 0,
      }),
    },
    emptyText: t("playground.reply.noText"),
    renderContent: renderAnswer(run),
    confidence: run.tokens?.length ? confidenceProps(run.tokens) : undefined,
    structured: run.structured
      ? {
          labels: {
            copy: t("playground.reply.copy"),
            copied: t("playground.reply.copied"),
            expandAll: t("playground.json.expandAll"),
            collapseAll: t("playground.json.collapseAll"),
          },
          invalid: t("playground.json.invalid"),
        }
      : undefined,
    notice:
      run.finishReason === "length"
        ? { reason: "stopped", title: t("playground.reply.lengthLimit") }
        : run.incomplete
          ? { reason: "stopped", title: t("playground.reply.incomplete") }
          : undefined,
    footer: (
      <>
        <ReplyConfidence run={run} streaming={streaming} />
      </>
    ),
  };
}
/** Web search is on unless this viewer turned it off: a question about today's weather should not need a toggle
 * (12-17, the user asked for Taipei's weather and got "I cannot browse"). The server still lets the model decide
 * whether to search; a time-sensitive ask is steered to search. */
const PARAMS_FLAG = "yunshu.console.playground.params";
function readParamsFlag(): boolean {
  try {
    return localStorage.getItem(PARAMS_FLAG) === "1";
  } catch {
    return false;
  }
}
const WEB_SEARCH_FLAG = "yunshu.console.playground.webSearch";
function readWebSearchFlag(): boolean {
  try {
    return localStorage.getItem(WEB_SEARCH_FLAG) !== "0";
  } catch {
    return true;
  }
}
function writeWebSearchFlag(on: boolean) {
  try {
    localStorage.setItem(WEB_SEARCH_FLAG, on ? "1" : "0");
  } catch {
    /* a per-viewer convenience */
  }
}

type PlaygroundProps = {
  /** False while another page is shown: the chat stays mounted so a running answer goes on. */
  active: boolean;
  connection: Connection;
  engine: Engine;
  initialModel: string;
  onInitialModel: () => void;
};
/** Hidden pages are not re-rendered by the engine polls (their own stream still updates them). */
/** Export, import and branching: fetched when the library dialog asks. */
const transfer = () => import("./playground-transfer");
const OPEN_KEY = "yunshu.console.playground.open:";
/** The conversation on screen, per service address and browser tab: a reload comes back to it. */
function openConversation(baseUrl: string, id?: string | null): string | null {
  try {
    if (id === null) sessionStorage.removeItem(OPEN_KEY + baseUrl);
    else if (id) sessionStorage.setItem(OPEN_KEY + baseUrl, id);
    return sessionStorage.getItem(OPEN_KEY + baseUrl);
  } catch {
    return null;
  }
}
/** How often a running answer is written to history. */
const SAVE_EVERY_MS = 1000;
export const Playground = memo(
  PlaygroundPage,
  (before, after) => !before.active && !after.active,
);
function PlaygroundPage({
  active,
  connection,
  engine,
  initialModel,
  onInitialModel,
}: PlaygroundProps) {
  const activeRef = useRef(active);
  activeRef.current = active;
  const documentLocale = useLocale();
  const siteIcon = useSiteIcons();
  // A phone: the per-column pickers and sampling fold behind one summary line, the results table becomes cards.
  const phone = !useMinWidth(640);
  const [colsOpen, setColsOpen] = useState(false);
  const toolsEverOpened = useRef(false);
  const ocrEverOpened = useRef(false);
  const libraryEverOpened = useRef(false);
  const codeEverOpened = useRef(false);
  const settingsEverOpened = useRef(false);
  const historyEverOpened = useRef(false);
  const deletedChats = useRef(new Map<string, HistoryEntry>());
  const [model, setModel] = useState(initialModel),
    [mode, setMode] = useState<Mode>("chat"),
    [dialect, setDialect] = useState<Dialect>("chat"),
    [codeOpen, setCodeOpen] = useState(false),
    [codeTab, setCodeTab] = useState<CodeLanguage>("curl"),
    [extraModels, setExtraModels] = useState<readonly string[]>([""]),
    [tempMode, setTempMode] = useState<readonly string[]>(["shared", "shared"]),
    [pair, setPair] = useState<Pair>([null, null]),
    [pairPrompt, setPairPrompt] = useState<Message | null>(null),
    [now, setNow] = useState(() => performance.now()),
    [draft, setDraft] = useState(""),
    [messages, setMessages] = useState<Message[]>([]),
    [loading, setLoading] = useState(false),
    [error, setErrorState] = useState<{
      message: string;
      detail?: string;
    } | null>(null),
    // the parameters sheet: closed at first, then as the viewer left it
    [settings, setSettings] = useState(readParamsFlag),
    [historyOpen, setHistoryOpen] = useState(false),
    [temperature, setTemperature] = useState(0.7),
    [system, setSystem] = useState(""),
    [branches, setBranches] = useState<Record<string, Branch>>({}),
    [editingId, setEditingId] = useState<string | null>(null),
    [maxTokens, setMaxTokens] = useState<number | null>(null),
    [sampling, setSampling] = useState<Sampling>({}),
    [thinking, setThinking] = useState("auto"),
    [jsonMode, setJsonMode] = useState("text"),
    [logprobs, setLogprobs] = useState(false),
    [webSearch, setWebSearch] = useState(readWebSearchFlag),
    [webFetch, setWebFetch] = useState(false),
    [codeTool, setCodeTool] = useState(false),
    [ocrOpen, setOcrOpen] = useState(false),
    [files, setFiles] = useState<Attached[]>([]),
    [usageOpen, setUsageOpen] = useState(false),
    [transcribing, setTranscribing] = useState(false),
    [viewing, setViewing] = useState<Attached | null>(null),
    [readingImage, setReadingImage] = useState(false),
    [libraryOpen, setLibraryOpen] = useState(false),
    [toolsOpen, setToolsOpen] = useState(false),
    [library, setLibrary] = useState<Library>({ presets: [], history: [] }),
    [libraryStored, setLibraryStored] = useState(true);
  // Compare columns: column 0 is `model`, the others are `extraModels` (column 1 is the old "B").
  const colModels = [model, ...extraModels];
  const modelB = extraModels[0] ?? "";
  const setModelB = (v: string) => setExtraModels((p) => [v, ...p.slice(1)]);
  // The conversation being kept in the history list; a new test or a resume changes it.
  const extras = useComposerExtras<Attached[]>();
  const mcp = useMcpConnectors(connection, active);
  const conversationId = useRef(newId());
  const setError = (message: string) =>
    setErrorState(message ? { message } : null);
  const controller = useRef<AbortController | null>(null),
    // X-Request-ID of the generation in flight, so Stop can cancel it server-side too.
    inflightId = useRef<string | null>(null),
    connectionRef = useRef(connection),
    mounted = useRef(true);
  connectionRef.current = connection;
  /** Abort the fetch and tell the engine to stop decoding: a dropped connection alone
   *  leaves the request parked for orphan adoption, still generating. */
  const stopRun = () => {
    const id = inflightId.current;
    controller.current?.abort();
    if (id)
      void cancelRequest(connectionRef.current, id, { timeoutMs: 5000 }).catch(
        () => {},
      );
  };
  /** The viewer's Stop: what waited behind the reply is not sent unasked, it returns to the composer. */
  const halt = () => {
    const waiting = extras.drain();
    if (waiting.length) {
      setDraft((d) =>
        [...waiting.map((q) => q.text), d].filter(Boolean).join("\n\n"),
      );
      setFiles((f) => [...waiting.flatMap((q) => q.extra), ...f]);
    }
    stopRun();
  };
  const haltRef = useRef(halt);
  haltRef.current = halt;
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      stopRun();
    };
  }, []);
  useEffect(() => () => toast.dismiss(UNDO_TOAST_ID), []);
  // Esc stops a running generation (unless a dialog has the key).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (
        !activeRef.current ||
        e.key !== "Escape" ||
        !controller.current ||
        e.defaultPrevented ||
        document.querySelector('[role="dialog"]')
      )
        return;
      haltRef.current();
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, []);
  useEffect(() => {
    if (!active) {
      setLibraryOpen(false);
      setHistoryOpen(false);
      setToolsOpen(false);
      setOcrOpen(false);
      setCodeOpen(false);
      return;
    }
  }, [active]);
  // "Test this model" from the library: taken once, also when the page was already mounted.
  useEffect(() => {
    if (!initialModel) return;
    setModel(initialModel);
    onInitialModel();
  }, [initialModel]);
  const [loadingModels, setLoadingModels] = useState<ReadonlySet<string>>(
    new Set(),
  );
  /** Load an unloaded model here, so a compare never needs a trip to Models. */
  async function loadHere(id: string) {
    setLoadingModels((s) => new Set(s).add(id));
    try {
      await loadModel(connection, id);
    } catch (e) {
      const { describeStreamError } = await import("./stream");
      if (mounted.current) setErrorState(describeStreamError(e));
    } finally {
      await engine.refresh();
      if (mounted.current)
        setLoadingModels((s) => {
          const next = new Set(s);
          next.delete(id);
          return next;
        });
    }
  }
  /** Choosing a model that is not loaded loads it (the loading state shows in the menu and under the composer). */
  function pickModel(id: string) {
    const m = engine.status?.models.find((x) => x.id === id);
    if (
      m &&
      !m.loaded &&
      !m.loading &&
      supportsChat(m) &&
      !loadingModels.has(id)
    )
      void loadHere(id);
  }
  useEffect(() => {
    if (!loading) return;
    const timer = window.setInterval(() => setNow(performance.now()), 100);
    return () => window.clearInterval(timer);
  }, [loading]);
  const models = engine.status?.models ?? [],
    chosen = models.find((m) => m.id === model),
    chosenB = models.find((m) => m.id === modelB),
    compare = mode === "compare",
    runnable = (m: typeof chosen) =>
      engine.phase === "online" && !!m?.loaded && supportsChat(m),
    canSend = compare
      ? colModels.every((id) => runnable(models.find((m) => m.id === id)))
      : runnable(chosen);
  // `#/playground?action=use&model=<id>`: a request's page opens the Playground on the model that served it.
  useRouteAction("playground", (action, q) => {
    const wanted = q.get("model");
    if (action === "use" && wanted) setModel(wanted);
    // `#/playground?action=compare&models=a,b,c`: the Models library's compare table opens the same models here.
    if (action === "compare") {
      const ids = (q.get("models") ?? "")
        .split(",")
        .filter(Boolean)
        .slice(0, 4);
      if (ids.length >= 2) {
        setMode("compare");
        setModel(ids[0]);
        setExtraModels(ids.slice(1));
        setTempMode(ids.map(() => "shared"));
        setPair([null, null]);
        setPairPrompt(null);
      }
    }
  });
  useEffect(() => {
    if (!model && models.length)
      setModel(
        (
          models.find((m) => m.loaded && supportsChat(m)) ??
          models.find((m) => m.loaded) ??
          models[0]
        ).id,
      );
  }, [model, models]);
  useEffect(() => {
    if (compare && !modelB && models.length)
      setModelB(
        models.find((m) => m.loaded && supportsChat(m) && m.id !== model)?.id ??
          model,
      );
  }, [compare, modelB, model, models]);
  const readDataUrl = (file: File, mime?: string) =>
    new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () =>
        typeof reader.result === "string"
          ? resolve(mime ? withMime(reader.result, mime) : reader.result)
          : reject(Error(t("playground.error.imageRead")));
      reader.onerror = () => reject(Error(t("playground.error.imageRead")));
      reader.readAsDataURL(file);
    });
  /** Add images and documents to the prompt; each file is checked on its own and the rest still attach. */
  async function addFiles(picked: File[]) {
    if (!picked.length) return;
    setReadingImage(true);
    setError("");
    const added: Attached[] = [];
    let problem = "";
    try {
      for (const file of picked) {
        if (files.length + added.length >= MAX_FILES) {
          problem = t("playground.error.tooManyFiles", { n: MAX_FILES });
          break;
        }
        try {
          if (IMAGE_TYPES.includes(file.type)) {
            if (file.size > 8 * 1024 * 1024) {
              problem ||= t("playground.error.imageType");
              continue;
            }
            added.push({
              kind: "image",
              name: file.name,
              url: await readDataUrl(file),
            });
          } else {
            const mime = documentMime(file);
            if (!mime || file.size > DOCUMENT_MAX_BYTES) {
              problem ||= file.type.startsWith("image/")
                ? t("playground.error.imageType")
                : t("playground.error.docType");
              continue;
            }
            added.push({
              kind: "doc",
              name: file.name,
              url: await readDataUrl(file, mime),
            });
          }
        } catch (e) {
          problem ||=
            e instanceof Error ? e.message : t("playground.error.imageRead");
        }
      }
      if (mounted.current) {
        if (added.length) setFiles((cur) => [...cur, ...added]);
        if (problem) setError(problem);
      }
    } finally {
      if (mounted.current) setReadingImage(false);
    }
  }
  if (toolsOpen) toolsEverOpened.current = true;
  if (ocrOpen) ocrEverOpened.current = true;
  if (libraryOpen) libraryEverOpened.current = true;
  if (codeOpen) codeEverOpened.current = true;
  if (settings) settingsEverOpened.current = true;
  if (historyOpen) historyEverOpened.current = true;
  // The library chunk loads in idle time, so the first open does not wait for it.
  useEffect(() => {
    // and so does the stream reader, so the first send does not wait for it
    const preload = () => {
      void import("./PlaygroundLibrary");
      void import("./stream");
    };
    if ("requestIdleCallback" in window) {
      const id = window.requestIdleCallback(preload);
      return () => window.cancelIdleCallback(id);
    }
    const id = setTimeout(preload, 1000);
    return () => clearTimeout(id);
  }, []);
  // OCR engines first, then any loaded VLM (the route falls back to one).
  const ocrModel =
    (engine.status?.models ?? []).find(
      (m) => ocrCapable(m) && /ocr/i.test(m.kind),
    )?.id ??
    (engine.status?.models ?? []).find(ocrCapable)?.id ??
    "";
  const isVlm = (m: typeof chosen) =>
      m?.kind.toLowerCase().includes("vlm") ?? false,
    supportsImage = compare
      ? colModels.every((id) => isVlm(models.find((m) => m.id === id)))
      : isVlm(chosen),
    hasImage =
      files.some((f) => f.kind === "image") ||
      messages.some((m) => m.files?.some((f) => f.kind === "image")),
    columnTemp = (i: number) =>
      (tempMode[i] ?? "shared") === "greedy" ? 0 : temperature;
  /** The chat-shaped request for one reply; each dialect maps it to its wire format. */
  function requestBody(
    cfg: { model: string; temperature: number },
    history: Message[],
    mcpReplay?: unknown[],
  ): CompletionBody {
    return {
      model: cfg.model,
      messages: [
        ...(system ? [{ role: "system", content: system }] : []),
        ...history.map((m) => ({
          role: m.role,
          content: m.files?.length
            ? [
                { type: "text" as const, text: m.content },
                ...m.files
                  .filter((f) => f.kind === "doc")
                  .map((f) => ({
                    type: "file" as const,
                    file: { filename: f.name, file_data: f.url },
                  })),
                ...m.files
                  .filter((f) => f.kind === "image")
                  .map((f) => ({
                    type: "image_url" as const,
                    image_url: { url: f.url },
                  })),
              ]
            : m.content,
        })),
      ],
      temperature: cfg.temperature,
      ...(maxTokens != null ? { max_tokens: maxTokens } : {}),
      ...wireSampling(sampling),
      stream_options: { include_usage: true },
      ...(thinking !== "auto" ? { enable_thinking: thinking === "on" } : {}),
      ...(jsonMode === "json"
        ? { response_format: { type: "json_object" as const } }
        : {}),
      ...(logprobs && dialect === "chat"
        ? { logprobs: true, top_logprobs: 5 }
        : {}),
      ...(webSearch ? { webSearch: true } : {}),
      // Web fetch is a Messages tool; code execution exists on Responses and Messages
      ...(webFetch && dialect === "messages" ? { webFetch: true } : {}),
      ...(codeTool && dialect !== "chat" ? { codeInterpreter: true } : {}),
      ...(mcp.chosen.length ? { mcp: mcp.chosen } : {}),
      ...(mcpReplay ? { mcpReplay } : {}),
    };
  }
  const [memoryWait, setMemoryWait] = useState(0);
  /** Count the seconds down; a stop ends the wait with the abort. */
  async function waitForMemory(seconds: number, signal: AbortSignal) {
    try {
      for (let left = Math.ceil(seconds); left > 0; left--) {
        setMemoryWait(left);
        await new Promise<void>((resolve, reject) => {
          const stopped = () => {
            clearTimeout(id);
            reject(signal.reason);
          };
          const id = setTimeout(() => {
            signal.removeEventListener("abort", stopped);
            resolve();
          }, 1000);
          signal.addEventListener("abort", stopped, { once: true });
          if (signal.aborted) stopped();
        });
      }
    } finally {
      setMemoryWait(0);
    }
  }
  /** Stream one reply; `patch` updates the owning Run state. Never throws on abort. */
  async function execute(
    c: AbortController,
    cfg: { model: string; temperature: number },
    history: Message[],
    patch: (fn: (r: Run) => Run) => void,
    mcpReplay?: unknown[],
  ) {
    const timing: RunTiming = { start: performance.now(), chunks: 0 };
    patch((r) => ({
      ...r,
      timing: { ...timing },
      wantedLogprobs: logprobs && dialect === "chat",
      structured: jsonMode === "json" && dialect !== "messages",
    }));
    // Chunks are applied once per animation frame: a long reply is not re-rendered (and its
    // Markdown re-parsed) per network chunk, and the logprob array is extended once per frame.
    const batcher = createDeltaBatcher<{
      content: string;
      reasoning: string;
      finishReason?: string | null;
      tokens: TokenLogprob[];
    }>(
      (p, n) =>
        p
          ? {
              content: p.content + n.content,
              reasoning: p.reasoning + n.reasoning,
              finishReason: n.finishReason ?? p.finishReason,
              tokens: n.tokens.length ? p.tokens.concat(n.tokens) : p.tokens,
            }
          : n,
      (b) => {
        if (!mounted.current) return;
        patch((m) => ({
          ...m,
          content: m.content + b.content,
          reasoning: (m.reasoning ?? "") + b.reasoning,
          finishReason: b.finishReason ?? m.finishReason,
          tokens: b.tokens.length
            ? (m.tokens ?? []).concat(b.tokens)
            : m.tokens,
          timing: { ...timing },
        }));
      },
    );
    if (mcp.chosen.length) await loadMcpEntries();
    const { MemoryBusy, describeStreamError, streamCompletion } =
      await import("./stream");
    const requestId = randomId();
    inflightId.current = requestId;
    const attempt = () =>
      streamCompletion(
        connection,
        requestBody(cfg, history, mcpReplay),
        (delta) => {
          if (!mounted.current) return;
          const t = performance.now();
          if (delta.content || delta.reasoning) {
            timing.chunks += 1;
            timing.firstAt ??= t;
          }
          if (delta.reasoning && !delta.content && timing.thinkEnd == null)
            timing.thinkStart ??= t;
          if (delta.content && timing.thinkStart != null) timing.thinkEnd ??= t;
          if (delta.usage) timing.usage = { ...timing.usage, ...delta.usage };
          const { search, sources } = delta;
          if (search) {
            // what is still batched arrived before this call
            batcher.flush();
            patch((m) => {
              const searches = mergeSearch(m.searches, { ...search, at: t });
              if (searches.length > (m.searches?.length ?? 0))
                searches[searches.length - 1].offset = {
                  reasoning: m.reasoning?.length ?? 0,
                  content: m.content.length,
                };
              return { ...m, searches };
            });
          }
          const { mcp: call, mcpItem } = delta;
          if (call) {
            batcher.flush();
            patch((m) => {
              const known = m.mcp?.find((c) => c.id === call.id);
              const offset = known?.offset ?? {
                reasoning: m.reasoning?.length ?? 0,
                content: m.content.length,
              };
              return {
                ...m,
                mcp: mergeMcp(m.mcp, { ...call, offset } as McpCall) as McpCall[],
              };
            });
          }
          // Responses: what a paused reply needs to be sent again once the person has answered
          if (mcpItem && dialect === "responses" && mcp.chosen.length)
            patch((m) => ({
              ...m,
              mcpItems:
                (mcpItem as { type?: string }).type === "reasoning"
                  ? m.mcpItems
                  : [...(m.mcpItems ?? []), mcpItem],
            }));
          if (sources)
            patch((m) => ({ ...m, sources: mergeSources(m.sources, sources) }));
          batcher.push({
            content: delta.content ?? "",
            reasoning: delta.reasoning ?? "",
            finishReason: delta.finishReason,
            tokens: delta.tokens ?? [],
          });
        },
        c.signal,
        dialect,
        requestId,
      );
    try {
      try {
        await attempt();
      } catch (e) {
        // no memory yet and nothing answered: wait as long as the engine asks, then ask once more
        if (!(e instanceof MemoryBusy) || timing.chunks > 0) throw e;
        await waitForMemory(e.retryAfterS, c.signal);
        await attempt();
      }
      batcher.flush();
      timing.endAt = performance.now();
      if (timing.thinkStart != null) timing.thinkEnd ??= timing.endAt;
      if (mounted.current) patch((m) => ({ ...m, timing: { ...timing } }));
    } catch (e) {
      batcher.flush();
      timing.endAt = performance.now();
      if (mounted.current) {
        setErrorState(
          c.signal.aborted
            ? { message: t("playground.error.stopped") }
            : describeStreamError(e),
        );
        patch((m) => ({ ...m, incomplete: true, timing: { ...timing } }));
      }
    } finally {
      if (inflightId.current === requestId) inflightId.current = null;
    }
  }
  async function send() {
    const content = extras.compose(draft);
    if (
      (!content && !files.length) ||
      readingImage ||
      (hasImage && !supportsImage)
    )
      return;
    const held = files;
    const clear = () => {
      setDraft("");
      setFiles([]);
      extras.taken();
    };
    // while a reply runs it waits its turn
    if (controller.current) {
      extras.wait(content, held);
      clear();
      return;
    }
    if (!canSend) return;
    clear();
    await deliver(content, held);
  }
  async function deliver(content: string, held: Attached[]) {
    await start(
      {
        id: randomId(),
        role: "user",
        content,
        model,
        temperature,
        at: Date.now(),
        ...(held.length ? { files: held } : {}),
      },
      messages,
    );
  }
  useEffect(() => {
    if (loading || compare || !canSend || controller.current) return;
    const head = extras.next();
    if (head) void deliver(head.text, head.extra);
    // the queue moves when a reply ends; deliver reads this render's chat
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loading, extras.queue, canSend, compare]);
  /** Ask the last question again: the newest reply is dropped and generated anew. */
  async function regenerate(other?: string) {
    if (!canSend || controller.current || compare) return;
    const at = messages.map((m) => m.role).lastIndexOf("user");
    if (at < 0) return;
    // The reply being replaced stays reachable as an earlier version.
    if (messages[at + 1]?.content) openBranch(at + 1);
    if (other && other !== model) {
      keepSettings.current = other;
      setModel(other);
    }
    await start(
      { ...messages[at], model: other ?? model, temperature },
      messages.slice(0, at),
    );
  }
  /** A place's versions are keyed by the message before it, so they survive switching an earlier place and back. */
  const branchKey = (i: number) => (i > 0 ? messages[i - 1].id : "root");
  /** Keep the conversation from `i` on as a version and make room for the new one. */
  function openBranch(i: number) {
    const key = branchKey(i),
      slot = branches[key] ?? { list: [messages.slice(i)], at: 0 },
      list = slot.list
        .map((v, j) => (j === slot.at ? messages.slice(i) : v))
        .concat([[]]);
    setBranches({ ...branches, [key]: { list, at: list.length - 1 } });
  }
  /** The person's answer to a tool that asked first: once every question is answered, the reply goes on. */
  async function answerApproval(i: number, id: string, approve: boolean) {
    const reply = messages[i];
    if (!reply?.mcp || controller.current || !canSend) return;
    const calls = reply.mcp.map((c) =>
      c.id === id ? { ...c, decision: approve } : c,
    );
    const answered = calls.filter((c) => c.type === "approval");
    const patch = (fn: (r: Run) => Run) =>
      setMessages((rows) =>
        rows.map((r) => (r.id === reply.id ? { ...r, ...fn(r) } : r)),
      );
    patch((r) => ({ ...r, mcp: calls }));
    if (answered.some((c) => c.decision === undefined)) return;
    const c = new AbortController();
    controller.current = c;
    setLoading(true);
    setError("");
    try {
      await execute(
        c,
        { model: reply.model, temperature: reply.temperature ?? temperature },
        sentHistory(messages.slice(0, i)),
        patch,
        [
          ...(reply.mcpItems ?? []),
          ...answered.map((a) => ({
            type: "mcp_approval_response",
            approval_request_id: a.id,
            approve: a.decision,
          })),
        ],
      );
    } finally {
      if (controller.current === c) {
        controller.current = null;
        if (mounted.current) setLoading(false);
      }
      void engine.refresh();
    }
  }
  function switchVersion(i: number, to: number) {
    if (controller.current) return;
    const key = branchKey(i),
      slot = branches[key];
    if (!slot || !slot.list[to]) return;
    const list = slot.list.map((v, j) =>
      j === slot.at ? messages.slice(i) : v,
    );
    setBranches({ ...branches, [key]: { list, at: to } });
    setMessages([...messages.slice(0, i), ...list[to]]);
  }
  /** Resend the prompt at `i` with new text; the old prompt and its replies stay as a version. */
  async function editResend(i: number, text: string) {
    if (
      !canSend ||
      controller.current ||
      compare ||
      messages[i]?.role !== "user"
    )
      return;
    openBranch(i);
    await start(
      { ...messages[i], id: randomId(), content: text, model, temperature },
      messages.slice(0, i),
    );
  }
  function pickFiles(picked: File[]) {
    if (loading || compare || readingImage) return;
    void addFiles(picked);
  }
  async function start(user: Message, base: Message[]) {
    const c = new AbortController();
    controller.current = c;
    setLoading(true);
    setError("");
    toast.dismiss(UNDO_TOAST_ID);
    try {
      if (compare) {
        const cfgs = colModels.map((id, i) => ({
          model: id,
          temperature: columnTemp(i),
        }));
        const blank = (i: number): Run => ({
          content: "",
          model: cfgs[i].model,
          temperature: cfgs[i].temperature,
        });
        setPairPrompt(user);
        setPair(cfgs.map((_, i) => (i === 0 ? blank(0) : null)));
        // Sequential on purpose: one GPU, and overlapping runs would skew timing.
        for (let i = 0; i < cfgs.length; i++) {
          if (c.signal.aborted) break;
          if (i > 0) setPair((p) => p.map((r, j) => (j === i ? blank(i) : r)));
          await execute(c, cfgs[i], [user], (fn) =>
            setPair((p) => p.map((cur, j) => (j === i && cur ? fn(cur) : cur))),
          );
        }
      } else {
        const id = randomId(),
          use = user.model || model,
          history = sentHistory([...base, user]);
        setMessages([
          ...base,
          user,
          { id, role: "assistant", content: "", model: use, temperature },
        ]);
        await execute(c, { model: use, temperature }, history, (fn) =>
          setMessages((rows) =>
            rows.map((m) => (m.id === id ? { ...m, ...fn(m) } : m)),
          ),
        );
      }
    } finally {
      if (controller.current === c) {
        controller.current = null;
        if (mounted.current) setLoading(false);
      }
      void engine.refresh();
    }
  }
  const lastId = messages.at(-1)?.id;
  const columnProps = {
    colModels,
    setModel,
    setExtraModels,
    tempMode,
    setTempMode,
    setPair,
    models,
    loading,
    loadingModels,
    pickModel,
    temperature,
  };
  const codeRequest = () => {
    const text = draft.trim() || "Hello";
    const past = sentHistory(messages);
    const pending: Message = {
      id: "code",
      role: "user",
      content: text,
      model,
      temperature,
      ...(files.length
        ? { files: files.filter((f) => f.kind === "doc" || supportsImage) }
        : {}),
    };
    return {
      dialect,
      baseUrl: connection.baseUrl,
      body: requestBody(
        { model, temperature: compare ? columnTemp(0) : temperature },
        compare ? [pending] : [...past, pending],
      ),
    };
  };
  // Presets and history: browser-local, per service address, never required.
  /** The newest library this tab holds: changes are written as the difference from it. */
  const libraryRef = useRef(library);
  /** The stored side of it (IndexedDB, loaded after the page). */
  const sync = useRef<Promise<LibrarySync> | null>(null);
  function showLibrary(next: Library) {
    libraryRef.current = next;
    setLibrary(next);
  }
  function updateLibrary(next: Library, chat?: string) {
    const before = libraryRef.current;
    showLibrary(next);
    void sync.current?.then(
      (s) => s.save(before, next, chat),
      () => setLibraryStored(false),
    );
  }
  useEffect(() => {
    const base = connection.baseUrl;
    let restored = false;
    const made = import("./library-sync").then(({ librarySync }) =>
      librarySync(base, {
        show: (next) => {
          showLibrary(next);
          const wanted = openConversation(base);
          const open = next.history.find((h) => h.id === wanted);
          if (!restored && open && !untouched.current.messages)
            restore.current(open);
          restored = true;
        },
        stored: setLibraryStored,
        forked: ({ from, entry }) => {
          if (conversationId.current !== from) return;
          conversationId.current = entry.id;
          openConversation(base, entry.id);
          toast.info(t("playground.library.history.forked"));
        },
      }),
    );
    // without the store nothing is saved: the page must not say otherwise
    made.catch(() => setLibraryStored(false));
    sync.current = made;
    return () => {
      void made.then(
        (s) => s.close(),
        () => {},
      );
      sync.current = null;
    };
  }, [connection.baseUrl]);
  const savedAt = useRef(0);
  useEffect(() => {
    // Keep the chat in the history list: the prompt as it is sent, the answer as it grows (compare runs are not kept).
    if (compare) return;
    if (loading && performance.now() - savedAt.current < SAVE_EVERY_MS) return;
    const running = loading ? messages.at(-1) : undefined;
    const done = messages.filter((m) => m.content.trim());
    if (!done.length) return;
    savedAt.current = performance.now();
    const current = libraryRef.current;
    const kept = current.history.find((h) => h.id === conversationId.current);
    // Versions: the one on screen is read from the live messages; the others were stored when switched away from.
    const toStored = (list: Message[]): HistoryMessage[] =>
      list
        .filter((m) => m.content.trim())
        .map((m) => ({
          id: m.id,
          role: m.role,
          content: m.content,
          ...(m.incomplete || m === running ? { incomplete: true } : {}),
          ...(m.files?.length ? { files: m.files } : {}),
          ...(m.at ? { at: m.at } : {}),
          ...(m.role === "assistant" && m.model ? { model: m.model } : {}),
        }));
    const stored: Record<string, HistoryBranch> = {};
    for (const [key, slot] of Object.entries(branches).slice(0, MAX_BRANCHES)) {
      const i =
        key === "root" ? 0 : messages.findIndex((m) => m.id === key) + 1;
      const list = slot.list.map((v, j) =>
        j === slot.at && (key === "root" || i > 0)
          ? toStored(messages.slice(i))
          : toStored(v),
      );
      if (list.length > 1 && list[slot.at]?.length)
        stored[key] = { at: slot.at, list };
    }
    const chat = toStored(done);
    // Opening a conversation is not a change: writing it again would look like one to the other tabs.
    if (
      kept &&
      !loading &&
      JSON.stringify(kept.messages) === JSON.stringify(chat)
    )
      return;
    const next = {
      ...current,
      history: upsertHistory(current.history, {
        id: conversationId.current,
        at: Date.now(),
        model,
        messages: chat,
        settings: {
          system,
          temperature,
          maxTokens,
          sampling,
          thinking: thinking === "on" || thinking === "off" ? thinking : "auto",
          format: jsonMode === "json" ? "json" : "text",
        },
        ...(kept?.custom ? { title: kept.title, custom: true } : {}),
        ...(kept?.pinned ? { pinned: true } : {}),
        ...(Object.keys(stored).length ? { branches: stored } : {}),
      }),
    };
    const dropped = current.history.filter(
      (h) => !next.history.some((n) => n.id === h.id),
    ).length;
    if (dropped)
      toast.info(t("playground.library.history.trimmed", { count: dropped }));
    updateLibrary(next, conversationId.current);
    openConversation(connection.baseUrl, conversationId.current);
    // The list is read, not watched: only a changed conversation writes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [messages, loading]);
  /** A change the library dialog asks for, made with the helpers it loads. */
  const edit = (
    change: (x: Awaited<ReturnType<typeof transfer>>, now: Library) => Library,
  ) =>
    void transfer().then((x) => updateLibrary(change(x, libraryRef.current)));
  const currentPreset = (): Omit<Preset, "id" | "name"> => ({
    system,
    temperature,
    maxTokens,
    sampling,
    thinking: thinking === "on" || thinking === "off" ? thinking : "auto",
    format: jsonMode === "json" ? "json" : "text",
    model,
  });
  // A model brings its saved parameters, except when a preset or a kept chat brought its own.
  const keepSettings = useRef<string | null>(null);
  useEffect(() => {
    const keep = keepSettings.current === model;
    keepSettings.current = null;
    const saved =
      !keep && model ? readDefault(connection.baseUrl, model) : null;
    if (!saved) return;
    setTemperature(saved.temperature);
    setMaxTokens(saved.maxTokens);
    setSampling(saved.sampling ?? {});
    setThinking(saved.thinking);
  }, [model, connection.baseUrl]);
  function applyBuiltin(id: (typeof BUILTIN_PRESETS)[number]["id"]) {
    const b = BUILTIN_PRESETS.find((x) => x.id === id)!;
    applyPreset(
      {
        system: "",
        temperature: b.temperature,
        maxTokens,
        sampling,
        thinking: "auto",
        format: b.format,
        model: "",
      },
      tr(`playground.library.builtin.${id}`),
    );
  }
  function applyPreset(p: Omit<Preset, "id" | "name">, name: string) {
    setSystem(p.system);
    setTemperature(p.temperature);
    setMaxTokens(p.maxTokens);
    setSampling(p.sampling ?? {});
    if (p.model && p.model !== model) keepSettings.current = p.model;
    setThinking(p.thinking);
    setJsonMode(p.format);
    if (p.model && models.some((m) => m.id === p.model)) setModel(p.model);
    toast.info(t("playground.library.preset.applied", { name }));
    setLibraryOpen(false);
  }
  function resume(entry: HistoryEntry) {
    if (loading) return;
    // an Undo of "New test" offered before this would now write over the resumed conversation
    toast.dismiss(UNDO_TOAST_ID);
    conversationId.current = entry.id;
    openConversation(connection.baseUrl, entry.id);
    void sync.current?.then(
      (s) => s.open(entry.id, entry.at),
      () => {},
    );
    setMode("chat");
    setPair([null, null]);
    setPairPrompt(null);
    setError("");
    setEditingId(null);
    const kept = entry.settings;
    // a chat saved before settings were stored must not inherit the previous chat's system prompt
    if (!kept) setSystem("");
    if (kept) {
      setSystem(kept.system);
      setTemperature(kept.temperature);
      setMaxTokens(kept.maxTokens);
      setSampling(kept.sampling ?? {});
      setThinking(kept.thinking);
      setJsonMode(kept.format);
    }
    const asMessage = (m: HistoryMessage): Message => ({
      id: m.id ?? newId(),
      role: m.role,
      content: m.content,
      model: m.model || entry.model || model,
      temperature: kept?.temperature ?? temperature,
      ...(m.at ? { at: m.at } : {}),
      ...(m.incomplete ? { incomplete: true } : {}),
      ...(m.files ? { files: m.files } : {}),
    });
    setBranches(
      Object.fromEntries(
        Object.entries(entry.branches ?? {}).map(([key, b]) => [
          key,
          { at: b.at, list: b.list.map((l) => l.map(asMessage)) },
        ]),
      ),
    );
    if (entry.model && models.some((m) => m.id === entry.model)) {
      if (entry.model !== model) keepSettings.current = entry.model;
      setModel(entry.model);
    }
    setMessages(entry.messages.map(asMessage));
    setLibraryOpen(false);
  }
  // What the async library read may still overwrite: nothing once the user has started a chat.
  const untouched = useRef({ messages: 0 });
  untouched.current.messages = messages.length;
  const restore = useRef(resume);
  restore.current = resume;
  function newTest() {
    // One chat is one state: messages, its other versions and its place in history leave and return together.
    const id = conversationId.current;
    if (messages.length || pairPrompt)
      toast.info(t("playground.header.cleared"), undefined, {
        id: UNDO_TOAST_ID,
        duration: UNDO_WINDOW_MS,
        action: {
          label: t("playground.header.undo"),
          onClick: () => {
            conversationId.current = id;
            openConversation(connection.baseUrl, id);
            setBranches(branches);
            setMessages(messages);
            setPair(pair);
            setPairPrompt(pairPrompt);
          },
        },
      });
    setMessages([]);
    setBranches({});
    setEditingId(null);
    setPair([null, null]);
    setPairPrompt(null);
    setError("");
    conversationId.current = newId();
    openConversation(connection.baseUrl, null);
  }
  const suggestions = (["a", "b", "c"] as const).map((k) =>
    tr(`playground.empty.example.${k}`),
  );
  const empty = (
    <ChatEmptyState
      title={
        compare
          ? t("playground.empty.compareTitle")
          : t("playground.empty.chatTitle")
      }
      subtitle={
        compare
          ? t("playground.empty.compareBody")
          : t("playground.empty.chatBody")
      }
      suggestions={suggestions}
      onSuggest={setDraft}
      disabled={loading}
      labels={{ suggestions: t("playground.empty.examples") }}
      suggestionsTestId="playground-examples"
    />
  );
  // the composer's "+" menu: a switch per tool, and a chip in the row for each that is on
  const composerTools: ChatComposerTool[] = [
    {
      id: "web_search",
      label: t("playground.web.switch"),
      description: t("playground.web.note"),
      icon: <Globe size={14} />,
      active: webSearch,
      onToggle: () => {
        setWebSearch(!webSearch);
        writeWebSearchFlag(!webSearch);
      },
    },
    {
      id: "web_fetch",
      label: t("playground.web.fetchSwitch"),
      description:
        dialect !== "messages" ? t("playground.web.fetchNote") : undefined,
      icon: <Download size={14} />,
      disabled: dialect !== "messages",
      active: webFetch && dialect === "messages",
      onToggle: () => setWebFetch(!webFetch),
    },
    {
      id: "code",
      label: t("playground.web.codeSwitch"),
      description:
        dialect === "chat" ? t("playground.web.codeNote") : undefined,
      icon: <Terminal size={14} />,
      disabled: dialect === "chat",
      active: codeTool && dialect !== "chat",
      onToggle: () => setCodeTool(!codeTool),
    },
  ];
  const tools: Array<ToolAction & { key: string }> = [
    {
      key: "library",
      icon: <BookMarked size={15} />,
      label: t("playground.library.open"),
      onClick: () => setLibraryOpen(true),
    },
    {
      key: "ocr",
      icon: <ScanText size={15} />,
      label: t("playground.ocr.open"),
      onClick: () => setOcrOpen(true),
      disabled: !ocrModel,
      title: ocrModel ? undefined : t("playground.ocr.unavailable"),
    },
    {
      key: "tools",
      icon: <Wrench size={15} />,
      label: t("playground.tools.open"),
      onClick: () => setToolsOpen(true),
    },
  ];
  const current = library.history.find((h) => h.id === conversationId.current);
  const firstPrompt = messages.find((m) => m.role === "user")?.content;
  const title =
    current?.title ||
    (firstPrompt ? firstPrompt.split("\n")[0].slice(0, 80) : "") ||
    t("playground.header.newTest");
  const toggleParams = () => {
    try {
      localStorage.setItem(PARAMS_FLAG, settings ? "0" : "1");
    } catch {
      /* a per-viewer convenience */
    }
    setSettings(!settings);
  };
  const header = (
    <div data-testid="playground-toolbar" className="relative z-1 shrink-0">
      <ChatHeader
        left={
          <div className="flex min-w-0 items-center gap-2.5">
            <span className="shrink-0">
              <BrandMark size={16} />
            </span>
            <div className="min-w-0">
              <span
                className="block truncate text-sm font-medium"
                title={title}
              >
                {title}
              </span>
              <span className="block truncate text-xs text-muted-foreground max-sm:hidden">
                {[model ? modelLabel(model) : null, DIALECT_LABEL[dialect]]
                  .filter(Boolean)
                  .join(" · ")}
              </span>
            </div>
          </div>
        }
        actions={
          <div className="flex items-center gap-1">
            <IconButton
              size="sm"
              className="lg:hidden"
              label={t("playground.library.tab.history")}
              icon={<History size={16} />}
              onClick={() => setHistoryOpen(true)}
            />
            <IconButton
              size="sm"
              label={t("playground.header.modeCompare")}
              aria-pressed={compare}
              className={
                compare ? "bg-selected max-sm:hidden" : "max-sm:hidden"
              }
              disabled={loading}
              icon={<Columns2 size={16} />}
              onClick={() => setMode(compare ? "chat" : "compare")}
            />
            <IconButton
              size="sm"
              className="max-sm:hidden"
              label={t("playground.header.viewCode")}
              icon={<Code2 size={16} />}
              onClick={() => setCodeOpen(true)}
            />
            <IconButton
              size="sm"
              label={t("playground.composer.params")}
              aria-pressed={settings}
              className={
                settings ? "bg-selected max-sm:hidden" : "max-sm:hidden"
              }
              icon={<SlidersHorizontal size={16} />}
              onClick={(e) => {
                e.currentTarget.focus();
                toggleParams();
              }}
            />
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <IconButton
                  size="sm"
                  label={t("playground.menu.more")}
                  icon={<MoreHorizontal size={16} />}
                />
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                {/* a phone: the header keeps history, this menu and new chat; the rest is here */}
                {phone &&
                  [
                    {
                      key: "compare",
                      icon: <Columns2 size={15} />,
                      label: t(
                        compare
                          ? "playground.header.modeChat"
                          : "playground.header.modeCompare",
                      ),
                      onClick: () => setMode(compare ? "chat" : "compare"),
                      disabled: loading,
                    },
                    {
                      key: "code",
                      icon: <Code2 size={15} />,
                      label: t("playground.header.viewCode"),
                      onClick: () => setCodeOpen(true),
                      disabled: false,
                    },
                    {
                      key: "params",
                      icon: <SlidersHorizontal size={15} />,
                      label: t("playground.composer.params"),
                      onClick: toggleParams,
                      disabled: false,
                    },
                  ].map((item) => (
                    <DropdownMenuItem
                      key={item.key}
                      disabled={item.disabled}
                      onSelect={item.onClick}
                    >
                      {item.icon}
                      {item.label}
                    </DropdownMenuItem>
                  ))}
                {tools.map((tool) => (
                  <DropdownMenuItem
                    key={tool.key}
                    disabled={tool.disabled}
                    title={tool.title}
                    onSelect={tool.onClick}
                  >
                    {tool.icon}
                    {tool.label}
                  </DropdownMenuItem>
                ))}
                {library.history.length > 0 && (
                  <DropdownMenuItem
                    className="text-error"
                    onSelect={() => void clearHistory()}
                  >
                    <Trash2 size={15} />
                    {t("playground.library.history.clear")}
                  </DropdownMenuItem>
                )}
              </DropdownMenuContent>
            </DropdownMenu>
            <IconButton
              size="sm"
              label={t("playground.header.newTest")}
              disabled={loading}
              icon={<SquarePen size={16} />}
              onClick={newTest}
            />
          </div>
        }
      />
      {compare && (
        <div className="flex flex-wrap items-center gap-2 px-4 pb-2 md:px-6">
          <Suspense fallback={<div aria-hidden="true" className="h-8" />}>
            <CompareHeader {...columnProps} phone={phone} />
          </Suspense>
        </div>
      )}
    </div>
  );
  async function clearHistory() {
    const sure = await confirm({
      variant: "danger",
      title: t("playground.library.history.clear"),
      confirmText: t("playground.library.history.clear"),
      cancelText: t("settings.admin.cancel"),
    });
    if (sure) updateLibrary({ ...libraryRef.current, history: [] });
  }
  const historyColumn = (
    <Suspense fallback={null}>
      <PlaygroundHistory
        history={library.history}
        activeId={conversationId.current}
        running={loading}
        onOpen={(entry) => {
          setHistoryOpen(false);
          resume(entry);
        }}
        onRename={(id, name) =>
          edit((x, now) => ({
            ...now,
            history: x.renameHistory(now.history, id, name),
          }))
        }
        onPin={(id, pinned) =>
          updateLibrary({
            ...libraryRef.current,
            history: libraryRef.current.history.map((h) =>
              h.id === id ? { ...h, pinned } : h,
            ),
          })
        }
        onDelete={(id) => {
          const gone = libraryRef.current.history.find((h) => h.id === id);
          if (gone) deletedChats.current.set(id, gone);
          edit((x, now) => ({
            ...now,
            history: x.deleteHistory(now.history, id),
          }));
        }}
        onRestore={(id) => {
          const gone = deletedChats.current.get(id);
          if (gone)
            updateLibrary({
              ...libraryRef.current,
              history: [gone, ...libraryRef.current.history].sort(
                (a, b) => b.at - a.at,
              ),
            });
        }}
        onBranch={(entry) =>
          edit((x, now) => x.branchInto(now, entry, entry.messages.length))
        }
        onExport={(entry, format) =>
          void transfer().then((x) => x.downloadConversation(entry, format))
        }
      />
    </Suspense>
  );
  const specNote = compare && (
    <p
      className="text-xs text-muted-foreground max-sm:sr-only"
      data-testid="spec-note"
    >
      {t("playground.compare.specNote")}
    </p>
  );
  const panelBody = (
    <Suspense fallback={null}>
      <PlaygroundPanel
        compare={compare}
        loading={loading}
        dialect={dialect}
        setDialect={setDialect}
        system={system}
        setSystem={setSystem}
        temperature={temperature}
        setTemperature={setTemperature}
        maxTokens={maxTokens}
        setMaxTokens={setMaxTokens}
        sampling={sampling}
        setSampling={setSampling}
        thinking={thinking}
        jsonMode={jsonMode}
        setJsonMode={setJsonMode}
        logprobs={logprobs}
        setLogprobs={setLogprobs}
        model={model}
        baseUrl={connection.baseUrl}
      />
    </Suspense>
  );
  const promptAttachments = (m: Message) => (
    <>
      {m.files?.map((f, i) =>
        f.kind === "image" ? (
          <ChatAttachment
            key={i}
            size="lg"
            className="mb-2"
            name={f.name}
            preview={
              <img
                src={f.url}
                alt={f.name}
                className="size-full object-cover"
              />
            }
            onOpen={() => setViewing(f)}
          />
        ) : (
          <ChatAttachment
            key={i}
            className="mb-2"
            data-testid="doc-chip"
            name={f.name}
            meta={t("playground.composer.documentMeta")}
            icon={<FileText size={16} />}
          />
        ),
      )}
    </>
  );
  const promptTurn = (m: Message) => (
    <ChatMessage role="user" density="compact" key={m.id}>
      {promptAttachments(m)}
      {m.content}
    </ChatMessage>
  );
  /** Keep the chat up to this reply as a conversation of its own; the whole one stays in the history. */
  function branchFrom(i: number) {
    if (controller.current) return;
    toast.dismiss(UNDO_TOAST_ID);
    conversationId.current = newId();
    openConversation(connection.baseUrl, conversationId.current);
    setMessages(messages.slice(0, i + 1));
    setBranches({});
    setEditingId(null);
    toast.success(t("playground.message.branched"));
  }
  const otherModels = composerModelItems(models, loadingModels).filter(
    (x) => x.id !== model && models.some((y) => y.id === x.id),
  );
  /** The bar under an answer: copy, try again (the last one), branch from here. */
  const replyBar = (m: Message, i: number) => {
    const last = lastId === m.id;
    const retry = !m.content && m.incomplete && last;
    if ((!m.content && !retry) || (loading && last)) return undefined;
    return {
      copy: m.content || undefined,
      onRetry: last ? (id?: string) => void regenerate(id) : undefined,
      retryModels:
        last && otherModels.length
          ? otherModels.map((x) => ({ id: x.id, label: modelLabel(x.id) }))
          : undefined,
      // at the last reply a branch would be the whole chat again, and a second choice would turn retry into a menu
      onBranch: !last ? () => branchFrom(i) : undefined,
      disabled: !canSend || loading,
      labels: {
        copy: t("playground.reply.copy"),
        copied: t("playground.reply.copied"),
        retry: t("playground.reply.regenerate"),
        branch: t("playground.library.history.branch"),
        more: t("requests.list.moreActions"),
        retryWith: t("playground.reply.retryWith"),
      },
    };
  };
  const transcript = compare ? (
    pairPrompt ? (
      <Suspense fallback={null}>
        <CompareTranscript
          colModels={colModels}
          pair={pair}
          loading={loading}
          now={now}
          phone={phone}
          columnTemp={columnTemp}
          prompt={promptTurn(pairPrompt)}
          stats={(run) => <ReplyStats run={run} now={now} />}
          reply={(run, streaming) => replyProps(run, streaming, siteIcon)}
        />
      </Suspense>
    ) : undefined
  ) : undefined;
  /** The lines between exchanges: a new day, another model. */
  const markers = (i: number): AgentChatEntry[] => {
    const m = messages[i];
    if (m.role !== "user") return [];
    const out: AgentChatEntry[] = [];
    const before = messages.slice(0, i);
    const day = (at: number) => new Date(at).toDateString();
    const prior = [...before]
      .reverse()
      .find((x) => x.role === "user" && x.at)?.at;
    if (m.at && (!prior || day(prior) !== day(m.at)))
      out.push({
        id: `day-${m.id}`,
        role: "marker",
        kind: "date",
        date: m.at,
        locale: documentLocale,
      });
    const was = [...before]
      .reverse()
      .find((x) => x.role === "assistant")?.model;
    const now = messages[i + 1]?.model;
    if (was && now && was !== now)
      out.push({
        id: `model-${m.id}`,
        role: "marker",
        kind: "model",
        label: t("playground.marker.model", { model: modelLabel(now) }),
      });
    return out;
  };
  const chatMessages: AgentChatEntry[] = compare
    ? []
    : messages.flatMap((m, i): AgentChatEntry[] => {
        const slot = branches[branchKey(i)],
          versions =
            slot && slot.list.length > 1
              ? {
                  index: slot.at,
                  count: slot.list.length,
                  onChange: (to: number) => switchVersion(i, to),
                  disabled: loading,
                  labels: {
                    group: t(
                      m.role === "user"
                        ? "playground.message.promptVersions"
                        : "playground.reply.versions",
                    ),
                    previous: t("playground.reply.prevVersion"),
                    next: t("playground.reply.nextVersion"),
                  },
                }
              : undefined;
        const row: AgentChatMessage =
          m.role === "user"
            ? {
                id: m.id,
                role: "user" as const,
                content: m.content,
                attachments: promptAttachments(m),
                versions,
                edit: {
                  onSubmit: (text: string) => void editResend(i, text),
                  disabled: loading || !canSend,
                  labels: {
                    open: t("playground.message.edit"),
                    field: t("playground.message.edit"),
                    save: t("playground.message.editSave"),
                    cancel: t("playground.message.editCancel"),
                  },
                },
              }
            : {
                id: m.id,
                role: "assistant" as const,
                versions,
                name: modelLabel(m.model),
                status: replyStatus(m, loading && lastId === m.id, now),
                badges: <ReplyStats run={m} now={now} brief />,
                actionBar: replyBar(m, i),
                onApprove: (id: string) => void answerApproval(i, id, true),
                onReject: (id: string) => void answerApproval(i, id, false),
                ...replyProps(m, loading && lastId === m.id, siteIcon),
              };
        return [...markers(i), row];
      });

  const context = usageOf(
    compare
      ? []
      : messages
          .filter((m) => m.role === "assistant")
          .map((m) => m.timing?.usage),
    chosen?.context_length,
  );
  // a spoken prompt: only with a speech model and a browser that gives the microphone
  const recorder = useRecorder();
  const speech =
    models.find((m) => m.kind === "asr" && m.loaded) ??
    models.find((m) => m.kind === "asr");
  async function toggleVoice() {
    if (!speech) return;
    if (!recorder.recording) return void recorder.start();
    const clip = await recorder.stop();
    if (!clip) return;
    setTranscribing(true);
    try {
      const { transcribe } = await import("./voice");
      const text = await transcribe(connection, speech, clip);
      if (text) setDraft((d) => (d.trim() ? `${d.trimEnd()} ${text}` : text));
    } catch (e) {
      toast.error(
        e instanceof Error ? e.message : t("playground.composer.voiceFailed"),
      );
    } finally {
      setTranscribing(false);
    }
  }
  useEffect(() => {
    if (recorder.error) toast.error(t("playground.composer.voiceFailed"));
  }, [recorder.error]);
  const composer: ChatComposerProps = {
    value: draft,
    onChange: setDraft,
    onSend: () => void send(),
    onStop: () => haltRef.current(),
    loading,
    sendWhileLoading: !compare,
    sendDisabled:
      (!canSend && !loading) || readingImage || (hasImage && !supportsImage),
    allowSendEmpty: files.length > 0 || extras.hasPastes,
    onVoice:
      speech && microphoneAvailable() && !transcribing
        ? () => void toggleVoice()
        : undefined,
    recording: recorder.recording,
    queue: extras.queueProps,
    longPaste: compare ? undefined : extras.longPaste,
    quote: extras.quoteProps,
    // the "/" menu: the saved presets, then the starter prompts
    commandItems: compare
      ? undefined
      : [
          ...BUILTIN_PRESETS.map((b) => ({
            id: `preset:${b.id}`,
            label: tr(`playground.library.builtin.${b.id}`),
            description: t("playground.library.builtin.summary", {
              temperature: fixed(b.temperature, 1),
            }),
          })),
          ...library.presets.map((x) => ({
            id: `saved:${x.id}`,
            label: x.name,
            description: t("playground.library.title"),
          })),
          ...suggestions.map((text, i) => ({
            id: `starter:${i}`,
            label: text,
            insertText: text,
          })),
        ],
    onCommandSelect: (item) => {
      const [kind, id] = item.id.split(":");
      if (kind === "preset")
        applyBuiltin(id as (typeof BUILTIN_PRESETS)[number]["id"]);
      else if (kind === "saved") {
        const saved = library.presets.find((x) => x.id === id);
        if (saved) applyPreset(saved, saved.name);
      }
    },
    meter: context.used ? (
      <Suspense fallback={null}>
        <ContextMeter
          {...context.context}
          labels={usageLabels()}
          formatTokens={formatTokens}
          onOpenDetails={() => setUsageOpen(true)}
        />
      </Suspense>
    ) : undefined,
    minRows: 1,
    onFiles: compare ? undefined : pickFiles,
    onEditLast: () => {
      const last = [...messages].reverse().find((m) => m.role === "user");
      if (last && !loading && canSend && !compare) setEditingId(last.id);
    },
    modelItems: compare ? undefined : composerModelItems(models, loadingModels),
    selectedModelId: compare ? undefined : model,
    onModelChange:
      compare || loading
        ? undefined
        : (id) => {
            setModel(id);
            pickModel(id);
          },
    tools: composerTools,
    connectors: compare ? undefined : mcp.connectors,
    // one picker for pictures and documents; a model that cannot see takes no pictures
    attach: compare
      ? undefined
      : {
          accept: [...(supportsImage ? IMAGE_TYPES : []), DOCUMENT_ACCEPT].join(
            ",",
          ),
        },
    effort: {
      label: t("playground.params.thinking"),
      value: thinking,
      options: [
        { value: "off", label: t("playground.params.effortOff") },
        { value: "auto", label: t("playground.params.effortAuto") },
        { value: "on", label: t("playground.params.effortOn") },
      ],
      onChange: (v) => setThinking(v as typeof thinking),
    },
    attachments: files.length ? (
      <ChatAttachmentList label={t("playground.composer.pendingFiles")}>
        {files.map((f, i) => (
          <ChatAttachment
            key={`${f.name}-${i}`}
            data-testid={f.kind === "image" ? "image-pending" : "doc-pending"}
            name={f.name}
            {...(f.kind === "image"
              ? {
                  // a picture is a tile, as in YunUI's workspace
                  size: "lg" as const,
                  preview: (
                    <img
                      src={f.url}
                      alt={t("playground.composer.pendingImage")}
                      className="size-full object-cover"
                    />
                  ),
                }
              : {
                  meta: t("playground.composer.documentMeta"),
                  icon: <FileText size={16} />,
                  status: readingImage
                    ? ("loading" as const)
                    : ("idle" as const),
                })}
            actions={
              <IconButton
                icon={<X size={13} />}
                label={
                  f.kind === "image"
                    ? t("playground.composer.removeImage")
                    : t("playground.composer.removeDocument")
                }
                disabled={loading}
                onClick={() => setFiles((cur) => cur.filter((_, j) => j !== i))}
              />
            }
          />
        ))}
      </ChatAttachmentList>
    ) : undefined,
    placeholder: t("playground.composer.placeholder"),
    labels: {
      send: t("playground.composer.send"),
      stop: t("playground.composer.stop"),
      drop: t("playground.composer.drop"),
      model: t("playground.model.testModel"),
      noModels:
        engine.phase !== "online" && isCalm(engine.outage.kind)
          ? t(
              engine.outage.kind === "paused"
                ? "models.picker.paused"
                : "models.picker.waiting",
            )
          : t("models.picker.noResults"),
      attach: t("playground.composer.addFiles"),
      more: t("playground.composer.addFilesAndTools"),
      tools: t("playground.panel.tools"),
      removeSource: (label) => t("playground.web.removeTool", { label }),
      connectors: t("playground.mcp.connectors"),
      connectorsOn: (count: number) =>
        t("playground.mcp.connectorsOn", { count }),
      connect: t("playground.mcp.connect"),
      reconnect: t("playground.mcp.reconnect"),
      connecting: t("playground.mcp.connecting"),
      manageConnectors: t("playground.mcp.manage"),
    },
  };
  const toLoad = [chosen, ...(compare ? [chosenB] : [])].filter(
    (m, i, all): m is NonNullable<typeof m> =>
      !!m && !m.loaded && supportsChat(m) && all.indexOf(m) === i,
  );
  const dockNotices = (
    <>
      {memoryWait > 0 && (
        <div data-testid="memory-wait">
          <ReplyNotice
            placement="dock"
            className="mb-2"
            reason="unavailable"
            title={t("playground.error.memoryWait", { s: memoryWait })}
          />
        </div>
      )}
      {error && (
        <ReplyNotice
          placement="dock"
          className="mb-2"
          // the user's own stop is not a failure
          reason={
            error.message === t("playground.error.stopped")
              ? "stopped"
              : "failed"
          }
          title={error.message}
          detail={error.detail}
          onDismiss={() => setError("")}
          labels={{ dismiss: t("playground.error.dismiss") }}
        />
      )}
      {!supportsImage && hasImage && (
        <ReplyNotice
          placement="dock"
          className="mb-2"
          reason="refused"
          title={t("playground.composer.needVision")}
        />
      )}
      {specNote && <div className="mb-2">{specNote}</div>}
      {!phone && compare && (
        <div className="mb-2">
          <Suspense fallback={null}>
            <CompareSampling {...columnProps} />
          </Suspense>
        </div>
      )}
      {!canSend && (engine.phase !== "online" || !toLoad.length) && (
        <ReplyNotice
          placement="dock"
          className="mb-2"
          reason="offline"
          title={
            engine.phase !== "online"
              ? t(
                  engine.outage.kind === "paused"
                    ? "playground.composer.paused"
                    : isCalm(engine.outage.kind)
                      ? "playground.composer.waiting"
                      : "playground.composer.offline",
                )
              : !supportsChat(chosen) || (compare && !supportsChat(chosenB))
                ? t("playground.composer.notChat")
                : t("playground.composer.notLoaded")
          }
        />
      )}
      {/* one line per model that has to be loaded first */}
      {!canSend &&
        engine.phase === "online" &&
        toLoad.map((m) => {
          const busy = loadingModels.has(m.id) || !!m.loading;
          return (
            <div key={m.id} data-testid="load-inline">
              <ReplyNotice
                placement="dock"
                className="mb-2"
                reason="unavailable"
                title={
                  busy
                    ? t("playground.model.loadingNow", {
                        name: modelLabel(m.id),
                      })
                    : t("playground.composer.notLoaded")
                }
                onRetry={busy ? undefined : () => void loadHere(m.id)}
                labels={{
                  retry: t("playground.model.loadAction", {
                    name: modelLabel(m.id),
                    size: sizeGb(m.size_gb),
                  }),
                }}
              />
            </div>
          );
        })}
    </>
  );
  // nothing to say under the composer unless the browser refuses to keep the chat
  const dockFootnote = (
    <p role="alert" className="mt-1.5 text-center text-[11px] text-error">
      {t("playground.composer.unstored")}
    </p>
  );
  return (
    <section
      className="flex min-h-0 w-full flex-1 bg-background text-left"
      data-testid="playground"
    >
      <div className="max-w-7xl">
        <PageHeader
          className="sr-only"
          title={t("shell.page.playground")}
          description={t("playground.page.desc")}
        />
      </div>
      {/* YunUI's workspace: the history beside the chat, told apart by its ground */}
      <div className="w-60 shrink-0 bg-muted-soft p-2 pb-[var(--island-clear,0px)] max-lg:hidden">
        {historyColumn}
      </div>
      {historyEverOpened.current && (
        <Sheet
          open={historyOpen}
          onClose={() => setHistoryOpen(false)}
          title={t("playground.library.tab.history")}
          closeLabel={t("playground.params.close")}
        >
          <div className="h-[70dvh]">{historyColumn}</div>
        </Sheet>
      )}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <AgentChat
          data-testid="playground-chat"
          // the shell's status capsules float over the bottom; the transcript keeps a scrollbar gutter on both sides
          // and the dock takes the same room (report D8)
          dockClassName="pb-[max(0.75rem,env(safe-area-inset-bottom),var(--island-clear,0px))]"
          header={header}
          assistantAvatar={<BrandMark size={20} />}
          empty={empty}
          wide={compare}
          jumpToLatestLabel={t("playground.jumpLatest")}
          list={{
            onQuote: compare ? undefined : extras.onQuote,
            labels: { quote: t("playground.message.quote") },
          }}
          messages={chatMessages}
          editingId={editingId}
          onEditingChange={setEditingId}
          composer={composer}
          notices={dockNotices}
          footnote={libraryStored ? undefined : dockFootnote}
        >
          {transcript}
        </AgentChat>
      </div>
      {(settings || settingsEverOpened.current) && (
        <Suspense fallback={null}>
          <PlaygroundSettingsSheet open={settings} onClose={toggleParams}>
            <div data-testid="playground-panel">{panelBody}</div>
          </PlaygroundSettingsSheet>
        </Suspense>
      )}
      {usageOpen && (
        <Suspense fallback={null}>
          <UsageDialog
            open
            onOpenChange={setUsageOpen}
            context={context.context}
            totals={context.totals}
            labels={usageLabels()}
            formatTokens={formatTokens}
          />
        </Suspense>
      )}
      {viewing && (
        <Suspense fallback={null}>
          <PlaygroundPicture
            picture={viewing}
            onClose={() => setViewing(null)}
          />
        </Suspense>
      )}
      {codeEverOpened.current && (
        <Suspense fallback={null}>
          <PlaygroundCodeDialog
            open={codeOpen}
            onOpenChange={setCodeOpen}
            tab={codeTab}
            onTabChange={setCodeTab}
            dialect={dialect}
            compare={compare}
            jsonMode={jsonMode}
            request={codeOpen ? codeRequest() : null}
          />
        </Suspense>
      )}
      {ocrEverOpened.current && (
        <Suspense fallback={null}>
          <OcrDialog
            open={ocrOpen}
            onClose={() => setOcrOpen(false)}
            connection={connection}
            model={ocrModel}
          />
        </Suspense>
      )}
      {toolsEverOpened.current && (
        <Suspense fallback={null}>
          <ToolsTester
            open={toolsOpen}
            onClose={() => setToolsOpen(false)}
            connection={connection}
            model={model}
          />
        </Suspense>
      )}
      {libraryEverOpened.current && (
        <Suspense fallback={null}>
          <PlaygroundLibrary
            connection={connection}
            open={libraryOpen}
            onClose={() => setLibraryOpen(false)}
            presets={library.presets}
            stored={libraryStored}
            currentPreset={currentPreset}
            onApplyBuiltin={applyBuiltin}
            onApply={(p) => applyPreset(p, p.name)}
            onSave={(p) => {
              edit((x, now) => ({
                ...now,
                presets: x.savePreset(now.presets, p),
              }));
              toast.success(
                t("playground.library.preset.saved", { name: p.name }),
              );
            }}
            onDeletePreset={(id) =>
              edit((x, now) => ({
                ...now,
                presets: x.deletePreset(now.presets, id),
              }))
            }
            onRename={(id, name) => {
              edit((x, now) => ({
                ...now,
                presets: x.updatePreset(now.presets, id, { name }),
              }));
              toast.success(t("playground.library.preset.updated", { name }));
            }}
            onOverwrite={(id) => {
              const name = library.presets.find((p) => p.id === id)?.name ?? "";
              const values = currentPreset();
              edit((x, now) => ({
                ...now,
                presets: x.updatePreset(now.presets, id, values),
              }));
              toast.success(t("playground.library.preset.updated", { name }));
            }}
            onExport={() =>
              void transfer().then((x) =>
                x.downloadLibrary(library, connection.baseUrl),
              )
            }
            onImport={(file) =>
              void transfer().then((x) =>
                x.importLibrary(
                  file,
                  () => libraryRef.current,
                  updateLibrary,
                  connection.baseUrl,
                ),
              )
            }
            onResume={resume}
          />
        </Suspense>
      )}
    </section>
  );
}
