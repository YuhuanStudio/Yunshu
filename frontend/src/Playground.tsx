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
  SegmentedTray,
  toast,
  StatusIndicator,
  Button,
  Card,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  IconButton,
  Input,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
  FileDropzone,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  Sheet,
  Slider,
  Switch,
  Tabs,
  TabsContent,
  TabsList,
  TabsTrigger,
  Textarea,
} from "@yuhuanowo/yunui";
import {
  ChatHeader,
  ChatMessage,
  GenerationStats,
} from "@yuhuanowo/yunui/chat";
import { BrandMark } from "./BrandMark";
import { pairText } from "./pair-text.ts";
import {
  AgentChat,
  AgentCompare,
  type AgentCompareColumn,
  type AgentChatEmptyState,
  type AgentChatMessage,
  type AgentChatStatus,
  type AgentReplyProps,
  type AgentTimelineEntry,
} from "@yuhuanowo/yunui/ai";
import {
  ChatAttachment,
  ChatAttachmentList,
  type ChatComposerProps,
} from "@yuhuanowo/yunui/chat";
import {
  PageHeader,
  probability,
  summarizeConfidence,
} from "@yuhuanowo/yunui/patterns";
import {
  ChevronDown,
  SlidersHorizontal,
  Plus,
  Sparkles,
  ImagePlus,
  FileText,
  Globe,
  Download,
  Terminal,
  X,
  BookMarked,
  ScanText,
  Wrench,
  Code2,
  Copy,
  MoreHorizontal,
  RefreshCw,
} from "lucide-react";
import {
  MemoryBusy,
  describeStreamError,
  streamCompletion,
  type CompletionBody,
  type Dialect,
  type SearchProgress,
  type TokenLogprob,
  type WebSource,
} from "./stream";
import {
  DOCUMENT_ACCEPT,
  DOCUMENT_MAX_BYTES,
  documentMime,
  withMime,
} from "./playground-files";
import { mergeSearch, mergeSources, sourceHost } from "./web-search";
import { ModelSelect } from "@yuhuanowo/yunui/pickers";
import { composerModelItems, selectModelOptions } from "./chat/model-items";
import { ErrorNote } from "./error-note";
import { UNDO_WINDOW_MS } from "./playground-ui-state";

const UNDO_TOAST_ID = "playground-undo";
import {
  buildSnippets,
  DIALECT_LABEL,
  type CodeLanguage,
} from "./playground-code";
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
import PlaygroundSampling from "./PlaygroundSampling";
import PlaygroundModelDefault from "./PlaygroundModelDefault";
import { readDefault } from "./playground-defaults.ts";
import { wireSampling, type Sampling } from "./playground-sampling.ts";
import { t, tr, useLocale } from "./i18n/index.ts";
import { useRouteAction } from "./useRouteAction";
import { Entity, ENTITY_CELL, NUM_CELL, TABLE_CLASS } from "./table-parts";
import { copyText, randomId } from "./secure-context.ts";
const CodeBlock = lazyPart(() =>
  import("@yuhuanowo/yunui/code").then((m) => ({ default: m.CodeBlock })),
);
const Markdown = lazyPart(() => import("./chat/AnswerMarkdown"));
type Run = {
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
};
type Message = Run & {
  id: string;
  role: "user" | "assistant";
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
const dialectOptions = (["chat", "responses", "messages"] as Dialect[]).map(
  (value) => ({ value, label: DIALECT_LABEL[value] }),
);
const codeTabs: { value: CodeLanguage; label: string; language: string }[] = [
  { value: "curl", label: "curl", language: "bash" },
  { value: "python", label: "Python", language: "python" },
  { value: "javascript", label: "JavaScript", language: "javascript" },
];
/** One run per compare column (2 to 4), in column order. */
type Pair = readonly (Run | null)[];

/** A, B, C, D: the label of compare column `i`. */
const columnLetter = (i: number) => String.fromCharCode(65 + i);
type ToolAction = {
  icon: ReactNode;
  label: string;
  onClick: () => void;
  disabled?: boolean;
  title?: string;
};
const seconds = (ms: number) => `${number(ms / 1000, 2)} s`;
const signed = (v: number, digits: number) =>
  `${v > 0 ? "+" : v < 0 ? "−" : ""}${number(Math.abs(v), digits)}`;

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
function ReplyStats({ run, now }: { run: Run; now: number }) {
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
      className="max-sm:min-h-8 max-sm:basis-full"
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

/** The composer writes "@Label" into the text when a tool is picked; the chips are the state, the text stays the user's words. */
function stripToolMentions(
  value: string,
  items: readonly { label: string }[],
): string {
  let out = value;
  for (const { label } of items) {
    const escaped = label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    out = out.replace(
      new RegExp(`(\\s?)@${escaped}(\\s?)`, "g"),
      (m: string, pre: string, post: string, at: number, whole: string) =>
        pre && post && at > 0 && at + m.length < whole.length ? " " : "",
    );
  }
  return out;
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
/** Map one reply's state onto YunUI's AgentReply: reasoning, one timeline of tool rows, the answer, its sources. */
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
  const tools: AgentTimelineEntry[] = (run.searches ?? []).map((q, i) => ({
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
  return {
    content: run.content,
    streaming,
    reasoning: run.reasoning?.trim()
      ? {
          content: run.reasoning,
          streaming: thinkingNow,
          doneLabel:
            !thinkingNow && thinkMs != null
              ? t("playground.reply.thoughtFor", {
                  s: number(thinkMs / 1000, 1),
                })
              : undefined,
          labels: { title: t("playground.reply.thinkTitle") },
        }
      : undefined,
    tools,
    toolsLabels: {
      summary: ({ tools: n }) => t("playground.web.usedTools", { n }),
      running: t("playground.web.statusRunning"),
      completed: t("playground.web.statusDone"),
      error: t("playground.web.statusFailed"),
    },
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
    footer: (
      <>
        <ReplyConfidence run={run} streaming={streaming} />
        {run.finishReason === "length" && (
          <p className="text-xs text-warning">
            {t("playground.reply.lengthLimit")}
          </p>
        )}
        {run.incomplete && (
          <p className="text-xs text-muted-foreground">
            {t("playground.reply.incomplete")}
          </p>
        )}
      </>
    ),
  };
}
/** Web search is on unless this viewer turned it off: a question about today's weather should not need a toggle
 * (12-17, the user asked for Taipei's weather and got "I cannot browse"). The server still lets the model decide
 * whether to search; a time-sensitive ask is steered to search. */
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
  useLocale();
  const siteIcon = useSiteIcons();
  const wide = useMinWidth(1280);
  // A phone: the per-column pickers and sampling fold behind one summary line, the results table becomes cards.
  const phone = !useMinWidth(640);
  const [colsOpen, setColsOpen] = useState(false);
  const toolsEverOpened = useRef(false);
  const ocrEverOpened = useRef(false);
  const libraryEverOpened = useRef(false);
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
    [settings, setSettings] = useState(false),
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
    [docOpen, setDocOpen] = useState(false),
    [attachmentOpen, setAttachmentOpen] = useState(false),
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
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      stopRun();
    };
  }, []);
  useEffect(() => () => toast.dismiss(UNDO_TOAST_ID), []);
  // Esc stops a running generation (unless a dialog has the key); the composer
  // takes focus on arrival where there is a keyboard.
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
      stopRun();
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, []);
  useEffect(() => {
    if (!active) {
      setLibraryOpen(false);
      setToolsOpen(false);
      setOcrOpen(false);
      setCodeOpen(false);
      return;
    }
    if (matchMedia("(pointer: fine)").matches)
      document
        .querySelector<HTMLTextAreaElement>(
          '[data-testid="playground"] textarea',
        )
        ?.focus({ preventScroll: true });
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
        setAttachmentOpen(false);
        setDocOpen(false);
      }
    } finally {
      if (mounted.current) setReadingImage(false);
    }
  }
  if (toolsOpen) toolsEverOpened.current = true;
  if (ocrOpen) ocrEverOpened.current = true;
  if (libraryOpen) libraryEverOpened.current = true;
  // The library chunk loads in idle time, so the first open does not wait for it.
  useEffect(() => {
    const preload = () => void import("./PlaygroundLibrary");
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
    const requestId = randomId();
    inflightId.current = requestId;
    const attempt = () =>
      streamCompletion(
        connection,
        requestBody(cfg, history),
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
          if (search)
            patch((m) => ({
              ...m,
              searches: mergeSearch(m.searches, { ...search, at: t }),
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
    if (
      !canSend ||
      !draft.trim() ||
      controller.current ||
      readingImage ||
      (hasImage && !supportsImage)
    )
      return;
    const content = draft.trim(),
      user: Message = {
        id: randomId(),
        role: "user",
        content,
        model,
        temperature,
        ...(files.length ? { files } : {}),
      };
    setDraft("");
    setFiles([]);
    await start(user, messages);
  }
  /** Ask the last question again: the newest reply is dropped and generated anew. */
  async function regenerate() {
    if (!canSend || controller.current || compare) return;
    const at = messages.map((m) => m.role).lastIndexOf("user");
    if (at < 0) return;
    // The reply being replaced stays reachable as an earlier version.
    if (messages[at + 1]?.content) openBranch(at + 1);
    await start({ ...messages[at], model, temperature }, messages.slice(0, at));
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
          history = sentHistory([...base, user]);
        setMessages([
          ...base,
          user,
          { id, role: "assistant", content: "", model, temperature },
        ]);
        await execute(c, { model, temperature }, history, (fn) =>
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
  const verdict = (() => {
    const [a, b] = pair;
    if (loading || !a?.timing?.endAt || !b?.timing?.endAt) return null;
    if (a.incomplete || b.incomplete || !a.content || !b.content) return null;
    return compareOutputs(
      { text: a.content, temperature: a.temperature },
      { text: b.content, temperature: b.temperature },
    );
  })();
  const deltas = (() => {
    const [a, b] = pair;
    if (loading || !a?.timing?.endAt || !b?.timing?.endAt) return null;
    const sa = runStats(a.timing, now),
      sb = runStats(b.timing, now);
    return {
      tps:
        sa.tokensPerSecond !== undefined && sb.tokensPerSecond !== undefined
          ? sb.tokensPerSecond - sa.tokensPerSecond
          : undefined,
      ttft:
        sa.ttftMs !== undefined && sb.ttftMs !== undefined
          ? sb.ttftMs - sa.ttftMs
          : undefined,
    };
  })();
  const modelOptions = selectModelOptions(models, loadingModels);
  /** A compare column's model menu: YunUI's ModelSelect on the same rows as the composer's model menu. */
  const modelSelect = (
    value: string,
    onChange: (v: string) => void,
    label: string,
    fill = false,
  ) => (
    <div
      className={`${fill ? "w-full" : "max-sm:w-full"} ${loading ? "pointer-events-none opacity-60" : ""}`}
      role="group"
      aria-label={label}
    >
      <ModelSelect
        options={modelOptions}
        value={value}
        onChange={(id) => {
          onChange(id);
          pickModel(id);
        }}
        align={fill ? "end" : "start"}
        className={fill ? "w-full" : "w-60 max-sm:w-full"}
        labels={{
          placeholder: label,
          search: t("models.picker.search"),
          clearSearch: t("models.picker.clearSearch"),
          noResults: t("models.picker.noResults"),
        }}
      />
    </div>
  );
  const codeRequest = (() => {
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
  })();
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
      model: entry.model || model,
      temperature: kept?.temperature ?? temperature,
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
  const empty: AgentChatEmptyState = {
    icon: <Sparkles size={22} />,
    title: compare
      ? t("playground.empty.compareTitle")
      : t("playground.empty.chatTitle"),
    description: compare
      ? t("playground.empty.compareBody")
      : t("playground.empty.chatBody"),
    suggestions,
    onPick: setDraft,
    disabled: loading,
    groupLabel: t("playground.empty.examples"),
    testId: "playground-examples",
  };
  const toolItems = [
    {
      id: "web_search",
      label: t("playground.web.switch"),
      description: t("playground.web.note"),
      icon: <Globe size={14} />,
    },
    {
      id: "web_fetch",
      label: t("playground.web.fetchSwitch"),
      description:
        dialect !== "messages" ? t("playground.web.fetchNote") : undefined,
      icon: <Download size={14} />,
      disabled: dialect !== "messages",
    },
    {
      id: "code",
      label: t("playground.web.codeSwitch"),
      description:
        dialect === "chat" ? t("playground.web.codeNote") : undefined,
      icon: <Terminal size={14} />,
      disabled: dialect === "chat",
    },
  ];
  const toolSelected = [
    ...(webSearch ? ["web_search"] : []),
    ...(webFetch && dialect === "messages" ? ["web_fetch"] : []),
    ...(codeTool && dialect !== "chat" ? ["code"] : []),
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
  const viewCode: ToolAction = {
    icon: <Code2 size={15} />,
    label: t("playground.header.viewCode"),
    onClick: () => setCodeOpen(true),
  };
  const newTestAction: ToolAction = {
    icon: <Plus size={15} />,
    label: t("playground.header.newTest"),
    onClick: newTest,
    disabled: loading,
  };
  const modeTray = (
    <SegmentedTray
      aria-label={t("playground.header.mode")}
      value={mode}
      onChange={(v) => !loading && setMode(v as Mode)}
      options={[
        { value: "chat", label: t("playground.header.modeChat") },
        { value: "compare", label: t("playground.header.modeCompare") },
      ]}
    />
  );
  const MAX_COLUMNS = 4;
  const addColumn = () => {
    if (colModels.length >= MAX_COLUMNS || loading) return;
    const free =
      models.find(
        (m) => m.loaded && supportsChat(m) && !colModels.includes(m.id),
      )?.id ?? model;
    setExtraModels((p) => [...p, free]);
    setTempMode((m) => [
      ...colModels.map((_, j) => m[j] ?? "shared"),
      "shared",
    ]);
  };
  const removeColumn = (i: number) => {
    if (colModels.length <= 2 || loading) return;
    setExtraModels((p) => p.filter((_, j) => j !== i - 1));
    setTempMode((m) =>
      colModels
        .filter((_, j) => j !== i)
        .map((_, j) => m[j >= i ? j + 1 : j] ?? "shared"),
    );
    setPair((p) => p.filter((_, j) => j !== i));
  };
  /** The model picker of compare column `i` (1 and up), with a remove button once there are more than two. */
  const extraSelect = (i: number, fill: boolean) => (
    <div
      key={i}
      className={`flex items-center gap-1 ${fill ? "w-full" : "max-sm:w-full"}`}
    >
      {modelSelect(
        colModels[i],
        (v) => setExtraModels((p) => p.map((x, j) => (j === i - 1 ? v : x))),
        i === 1
          ? t("playground.model.compareModel")
          : t("playground.compare.column", { side: columnLetter(i) }),
        fill,
      )}
      {colModels.length > 2 && (
        <IconButton
          icon={<X size={14} />}
          label={t("playground.compare.removeColumn", {
            side: columnLetter(i),
          })}
          disabled={loading}
          onClick={() => removeColumn(i)}
        />
      )}
    </div>
  );
  const addColumnButton = compare && colModels.length < MAX_COLUMNS && (
    <Button
      size="sm"
      variant="outline"
      disabled={loading}
      onClick={addColumn}
      data-testid="compare-add-column"
    >
      <Plus size={14} />
      {t("playground.compare.addColumn")}
    </Button>
  );
  const compareSampling = compare && (
    <div className="space-y-2 text-xs text-muted-foreground">
      {colModels.map((_, i) => (
        <div key={i} className="flex items-center justify-between gap-2">
          <span>
            {t("playground.compare.sampling", { side: columnLetter(i) })}
          </span>
          <SegmentedTray
            aria-label={t("playground.compare.samplingLabel", {
              side: columnLetter(i),
            })}
            value={tempMode[i] ?? "shared"}
            onChange={(v) =>
              !loading &&
              setTempMode((m) =>
                colModels.map((_, j) => (j === i ? v : (m[j] ?? "shared"))),
              )
            }
            options={[
              {
                value: "shared",
                label: t("playground.compare.shared", {
                  t: number(temperature, 1),
                }),
              },
              { value: "greedy", label: t("playground.compare.greedy") },
            ]}
          />
        </div>
      ))}
    </div>
  );
  // Compare's column menus sit in the header off the wide layout (the side panel holds them on a wide one);
  // in a chat the model is the composer's own menu, so the header carries only the mode and the actions.
  const header = (
    <ChatHeader
      className="sm:h-auto sm:min-h-[62px] sm:flex-wrap sm:py-2.5"
      left={
        <div
          className="flex min-w-0 flex-1 flex-wrap items-center gap-x-2 gap-y-2"
          data-testid="playground-toolbar"
        >
          {modeTray}
          {!wide && compare && phone && (
            <div
              className="flex w-full min-w-0 flex-col gap-2"
              data-testid="compare-columns"
            >
              <div className="flex min-w-0 items-center gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  className="min-w-0 flex-1 justify-start"
                  aria-expanded={colsOpen}
                  aria-label={t("playground.compare.editColumns")}
                  data-testid="compare-columns-toggle"
                  onClick={() => setColsOpen((o) => !o)}
                >
                  <span className="min-w-0 flex-1 truncate">
                    {colModels
                      .map(
                        (id, i) =>
                          `${columnLetter(i)} ${modelLabel(id)}${tempMode[i] === "greedy" ? " · T=0" : ""}`,
                      )
                      .join(" · ")}
                  </span>
                  <ChevronDown
                    size={14}
                    className={`shrink-0 transition-transform ${colsOpen ? "rotate-180" : ""}`}
                  />
                </Button>
                {addColumnButton}
              </div>
              {colsOpen && (
                <div className="flex flex-col gap-2">
                  {modelSelect(
                    model,
                    setModel,
                    t("playground.model.testModel"),
                  )}
                  {colModels.slice(1).map((_, k) => extraSelect(k + 1, false))}
                  {compareSampling}
                </div>
              )}
            </div>
          )}
          {!wide && compare && !phone && (
            <div
              className="flex min-w-0 flex-1 flex-wrap items-center gap-2 max-sm:flex-col max-sm:items-stretch sm:basis-auto"
              data-testid="playground-pickers"
            >
              {modelSelect(model, setModel, t("playground.model.testModel"))}
              {colModels.slice(1).map((_, k) => extraSelect(k + 1, false))}
              {addColumnButton}
            </div>
          )}
        </div>
      }
      actions={
        <>
          {wide ? (
            <>
              <Button
                variant="ghost"
                size="sm"
                className="h-8"
                onClick={viewCode.onClick}
              >
                {viewCode.icon}
                {viewCode.label}
              </Button>
              <Button
                variant="secondary"
                size="sm"
                className="h-8"
                disabled={newTestAction.disabled}
                onClick={newTestAction.onClick}
              >
                {newTestAction.icon}
                {newTestAction.label}
              </Button>
            </>
          ) : (
            <>
              <Button
                variant="secondary"
                size="sm"
                className="h-8"
                disabled={loading}
                aria-label={t("playground.composer.params")}
                onClick={(e) => {
                  e.currentTarget.focus();
                  setSettings(true);
                }}
              >
                <SlidersHorizontal size={15} />
                <span className="max-sm:sr-only">
                  {t("playground.panel.toggle")}
                </span>
              </Button>
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button
                    variant="ghost"
                    size="sm"
                    className="h-8 w-8 px-0"
                    aria-label={t("playground.menu.more")}
                  >
                    <MoreHorizontal size={16} />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end">
                  {[newTestAction, viewCode, ...tools].map((a) => (
                    <DropdownMenuItem
                      key={a.label}
                      disabled={a.disabled}
                      onSelect={a.onClick}
                    >
                      {a.icon}
                      {a.label}
                    </DropdownMenuItem>
                  ))}
                </DropdownMenuContent>
              </DropdownMenu>
            </>
          )}
        </>
      }
    />
  );
  const section = (title: string, body: ReactNode) => (
    <section className="space-y-2.5 border-b border-border px-4 py-3.5 last:border-b-0">
      <h3 className="text-xs font-medium text-muted-foreground">{title}</h3>
      {body}
    </section>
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
    <>
      {section(
        compare ? t("playground.panel.model") : t("playground.panel.format"),
        <div className="space-y-2">
          {wide &&
            compare &&
            modelSelect(model, setModel, t("playground.model.testModel"), true)}
          {wide &&
            compare &&
            colModels.slice(1).map((_, k) => extraSelect(k + 1, true))}
          {wide && addColumnButton}
          <div role="group" aria-label={t("playground.header.apiFormat")}>
            <CustomSelect
              className="w-full [&>div>button]:h-8 [&>div>button]:text-xs"
              value={dialect}
              disabled={loading}
              onChange={(v) => setDialect(v as Dialect)}
              options={dialectOptions}
            />
          </div>
        </div>,
      )}
      {section(
        t("playground.panel.tools"),
        <div className="space-y-2.5">
          <div className="grid grid-cols-3 gap-1.5">
            {tools.map((tool) => (
              <Button
                key={tool.key}
                variant="secondary"
                size="sm"
                className="h-auto flex-col gap-1 px-1 py-2 text-xs"
                disabled={tool.disabled}
                title={tool.title}
                onClick={tool.onClick}
              >
                {tool.icon}
                <span className="max-w-full whitespace-normal text-center leading-tight">
                  {tool.label}
                </span>
              </Button>
            ))}
          </div>
        </div>,
      )}
      {section(
        t("playground.panel.prompt"),
        <Textarea
          id="system"
          aria-label={t("playground.params.system")}
          className="min-h-16 resize-y text-xs"
          value={system}
          onChange={(e) => setSystem(e.target.value)}
        />,
      )}
      {section(
        t("playground.panel.sampling"),
        <div className="space-y-4">
          <div>
            <div className="mb-2 flex items-center justify-between text-xs">
              <span>{t("playground.params.temperature")}</span>
              <span className="tabular-nums text-muted-foreground">
                {fixed(temperature, 1)}
              </span>
            </div>
            <Slider
              label={t("playground.params.temperature")}
              value={[temperature]}
              onValueChange={(v) => setTemperature(v[0])}
              min={0}
              max={2}
              step={0.1}
            />
          </div>
          <div className="flex items-center justify-between gap-3 text-xs">
            <label htmlFor="max-tokens">
              {t("playground.params.maxTokens")}
            </label>
            <Input
              id="max-tokens"
              type="number"
              min={1}
              max={32768}
              className="h-8 w-36 text-right text-xs"
              placeholder={t("playground.params.maxTokensAuto")}
              value={maxTokens ?? ""}
              onChange={(e) =>
                setMaxTokens(
                  e.target.value === ""
                    ? null
                    : Math.max(1, Math.min(32768, Number(e.target.value) || 1)),
                )
              }
            />
          </div>
          <PlaygroundSampling value={sampling} onChange={setSampling} />
          <div className="space-y-1.5">
            <p className="text-xs">{t("playground.params.thinking")}</p>
            <SegmentedTray
              aria-label={t("playground.params.thinking")}
              value={thinking}
              onChange={setThinking}
              options={[
                { value: "auto", label: t("playground.params.thinkAuto") },
                { value: "on", label: t("playground.params.thinkOn") },
                { value: "off", label: t("playground.params.thinkOff") },
              ]}
            />
          </div>
          <div className="space-y-1.5">
            <p className="text-xs">{t("playground.params.format")}</p>
            <SegmentedTray
              aria-label={t("playground.params.format")}
              value={jsonMode}
              onChange={setJsonMode}
              options={[
                { value: "text", label: t("playground.params.formatText") },
                { value: "json", label: "JSON" },
              ]}
            />
            {(jsonMode === "json" || dialect === "messages") && (
              <p className="text-xs text-muted-foreground">
                {dialect === "messages"
                  ? t("playground.params.noJson")
                  : t("playground.params.jsonNote")}
              </p>
            )}
          </div>
          <div className="space-y-1.5">
            <label className="flex items-center justify-between gap-3 text-xs">
              {t("playground.params.logprobs")}
              <Switch
                label={t("playground.params.logprobs")}
                checked={logprobs}
                onCheckedChange={setLogprobs}
                disabled={dialect !== "chat"}
              />
            </label>
            {(logprobs || dialect !== "chat") && (
              <p className="text-xs text-muted-foreground">
                {dialect === "chat"
                  ? t("playground.params.logprobsNote")
                  : t("playground.params.logprobsOther")}
              </p>
            )}
          </div>
          {model && !compare && (
            <PlaygroundModelDefault
              baseUrl={connection.baseUrl}
              model={model}
              current={{
                temperature,
                maxTokens,
                ...(Object.keys(sampling).length ? { sampling } : {}),
                thinking:
                  thinking === "on" || thinking === "off" ? thinking : "auto",
              }}
            />
          )}
          {wide && compareSampling}
          {wide && specNote}
        </div>,
      )}
    </>
  );
  const promptAttachments = (m: Message) => (
    <>
      {m.files?.map((f, i) =>
        f.kind === "image" ? (
          <img
            key={i}
            src={f.url}
            alt={f.name}
            className="mb-2 max-h-56 max-w-full rounded-lg object-contain"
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
  /** One row under the answer, as in YunUI's streaming text: copy and retry, then the "N sources" control. */
  const replyActions = (m: Message) => {
    const retry = !m.content && m.incomplete && lastId === m.id;
    if ((!m.content && !retry) || (loading && lastId === m.id))
      return undefined;
    const buttons = (
      <>
        {!retry && (
          <IconButton
            icon={<Copy size={14} />}
            label={t("playground.reply.copy")}
            onClick={() =>
              void copyText(m.content)
                .then(() => toast.success(t("playground.reply.copied")))
                .catch(() => {})
            }
          />
        )}
        {lastId === m.id && (
          <IconButton
            icon={<RefreshCw size={14} />}
            label={t("playground.reply.regenerate")}
            disabled={!canSend}
            onClick={() => void regenerate()}
          />
        )}
      </>
    );
    return buttons;
  };
  const compareColumns: AgentCompareColumn[] = colModels.map((_, i) => {
    const run = pair[i] ?? null;
    return {
      id: String(i),
      "data-testid": `compare-col-${columnLetter(i).toLowerCase()}`,
      tag: columnLetter(i),
      title: modelLabel(colModels[i]),
      meta: (
        <>
          <span className="text-xs tabular-nums text-muted-foreground">
            T={number(run?.temperature ?? columnTemp(i), 1)}
          </span>
          {run && <ReplyStats run={run} now={now} />}
          {colModels.length > 2 &&
            i > 0 &&
            (() => {
              const a = pair[0];
              if (
                loading ||
                !a?.timing?.endAt ||
                !run?.timing?.endAt ||
                a.incomplete ||
                run.incomplete ||
                !a.content ||
                !run.content
              )
                return null;
              const v = compareOutputs(
                { text: a.content, temperature: a.temperature },
                { text: run.content, temperature: run.temperature },
              );
              return (
                <span
                  className="text-xs text-muted-foreground"
                  data-testid={`compare-verdict-${columnLetter(i).toLowerCase()}`}
                >
                  {v.kind === "identical"
                    ? t("playground.compare.sameAs", { side: "A" })
                    : t("playground.compare.differsFrom", {
                        side: "A",
                        offset: number(v.offset, 0),
                      })}
                </span>
              );
            })()}
        </>
      ),
      reply: run
        ? replyProps(run, loading && !run.timing?.endAt, siteIcon)
        : undefined,
      placeholder: loading
        ? t("playground.compare.queued")
        : t("playground.compare.notRun"),
    };
  });
  const transcript = compare ? (
    pairPrompt ? (
      <div className="space-y-4" data-testid="compare">
        {promptTurn(pairPrompt)}
        <AgentCompare columns={compareColumns}>
          {colModels.length === 2 && (deltas || verdict) && (
            <Card
              className="flex flex-wrap items-center gap-2 p-3 tabular-nums"
              data-testid="compare-delta"
            >
              <span className="text-xs text-muted-foreground">
                {t("playground.compare.bVsA")}
              </span>
              {deltas?.tps !== undefined && (
                <span className="text-xs text-muted-foreground">
                  Δ tok/s {signed(deltas.tps, 1)}
                </span>
              )}
              {deltas?.ttft !== undefined && (
                <span className="text-xs text-muted-foreground">
                  {t("playground.compare.deltaTtft", {
                    value: signed(deltas.ttft, 0),
                  })}
                </span>
              )}
              {verdict?.kind === "identical" &&
                (verdict.greedy ? (
                  <StatusIndicator
                    status="online"
                    className="gap-1.5 text-xs text-muted-foreground"
                  >
                    {t("playground.compare.identical")}
                  </StatusIndicator>
                ) : (
                  <span className="text-xs text-muted-foreground">
                    {t("playground.compare.sameText")}
                  </span>
                ))}
              {verdict?.kind === "diverged" && (
                <StatusIndicator
                  status="away"
                  className="gap-1.5 text-xs text-muted-foreground"
                >
                  {t("playground.compare.diverged", {
                    offset: number(verdict.offset, 0),
                  })}
                </StatusIndicator>
              )}
            </Card>
          )}
          {colModels.length > 2 &&
            !loading &&
            pair.length === colModels.length &&
            pair.every((r) => r?.timing?.endAt) && (
              <Card
                className="space-y-2 overflow-hidden p-0"
                data-testid="compare-table"
              >
                {phone ? (
                  <div className="space-y-2 px-3 pt-3">
                    {pair.map((run, i) => {
                      const st = run?.timing ? runStats(run.timing, now) : null;
                      const first = pair[0]?.timing
                        ? runStats(pair[0].timing, now)
                        : null;
                      const delta = (v?: number, base?: number, d = 0) =>
                        i > 0 && v !== undefined && base !== undefined ? (
                          <span className="ml-1 text-xs text-muted-foreground">
                            {signed(v - base, d)}
                          </span>
                        ) : null;
                      const cell = (label: string, value: ReactNode) => (
                        <div className="min-w-0">
                          <dt className="text-xs text-muted-foreground">
                            {label}
                          </dt>
                          <dd className="font-mono text-sm tabular-nums">
                            {value}
                          </dd>
                        </div>
                      );
                      return (
                        <div
                          key={i}
                          className="rounded-xl border border-border p-3"
                          data-testid={`compare-row-${columnLetter(i).toLowerCase()}`}
                        >
                          <p className="mb-2 truncate text-sm">
                            <span className="text-xs font-medium text-muted-foreground">
                              {columnLetter(i)}
                            </span>{" "}
                            {modelLabel(colModels[i])}{" "}
                            <span className="text-xs text-muted-foreground">
                              {t("playground.compare.order", { n: i + 1 })}
                            </span>
                          </p>
                          <dl className="grid grid-cols-2 gap-x-3 gap-y-2">
                            {cell(
                              t("playground.compare.col.ttft"),
                              <>
                                {st?.ttftMs !== undefined
                                  ? `${number(st.ttftMs, 0)} ms`
                                  : "—"}
                                {delta(st?.ttftMs, first?.ttftMs)}
                              </>,
                            )}
                            {cell(
                              t("playground.compare.col.tps"),
                              <>
                                {st?.tokensPerSecond !== undefined
                                  ? number(st.tokensPerSecond, 1)
                                  : "—"}
                                {delta(
                                  st?.tokensPerSecond,
                                  first?.tokensPerSecond,
                                  1,
                                )}
                              </>,
                            )}
                            {cell(
                              t("playground.compare.col.tokens"),
                              st ? number(st.tokens, 0) : "—",
                            )}
                            {cell(
                              t("playground.compare.col.cached"),
                              st?.cachedTokens !== undefined
                                ? number(st.cachedTokens, 0)
                                : "—",
                            )}
                            {cell(
                              t("playground.compare.col.finish"),
                              run?.finishReason ?? "—",
                            )}
                          </dl>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <Table
                    scrollLabel={t("playground.compare.tableAria")}
                    className={TABLE_CLASS}
                  >
                    <Thead>
                      <Tr>
                        <Th className="w-full">
                          {t("playground.compare.col.run")}
                        </Th>
                        <Th className="w-[1%] whitespace-nowrap" align="right">
                          {t("playground.compare.col.ttft")}
                        </Th>
                        <Th className="w-[1%] whitespace-nowrap" align="right">
                          {t("playground.compare.col.tps")}
                        </Th>
                        <Th className="w-[1%] whitespace-nowrap" align="right">
                          {t("playground.compare.col.tokens")}
                        </Th>
                        <Th className="w-[1%] whitespace-nowrap" align="right">
                          {t("playground.compare.col.cached")}
                        </Th>
                        <Th className="text-center w-[1%] whitespace-nowrap">
                          {t("playground.compare.col.finish")}
                        </Th>
                      </Tr>
                    </Thead>
                    <Tbody>
                      {pair.map((run, i) => {
                        const st = run?.timing
                          ? runStats(run.timing, now)
                          : null;
                        const first = pair[0]?.timing
                          ? runStats(pair[0].timing, now)
                          : null;
                        const delta = (v?: number, base?: number, d = 0) =>
                          i > 0 && v !== undefined && base !== undefined
                            ? signed(v - base, d)
                            : undefined;
                        return (
                          <Tr
                            key={i}
                            data-testid={`compare-row-${columnLetter(i).toLowerCase()}`}
                          >
                            <Td
                              label={t("playground.compare.col.run")}
                              className={ENTITY_CELL}
                            >
                              <Entity
                                icon={
                                  <LocalModelIcon id={colModels[i]} size={28} />
                                }
                                name={modelLabel(colModels[i])}
                                title={colModels[i]}
                                badges={
                                  <span className="shrink-0 whitespace-nowrap text-xs font-normal text-muted-foreground">
                                    {columnLetter(i)} ·{" "}
                                    {t("playground.compare.order", {
                                      n: i + 1,
                                    })}
                                  </span>
                                }
                              />
                            </Td>
                            <Td
                              label={t("playground.compare.col.ttft")}
                              className={NUM_CELL}
                            >
                              <span>
                                {st?.ttftMs !== undefined
                                  ? `${number(st.ttftMs, 0)} ms`
                                  : "—"}
                                {delta(st?.ttftMs, first?.ttftMs) && (
                                  <span className="ml-1 text-xs text-muted-foreground">
                                    {delta(st?.ttftMs, first?.ttftMs)}
                                  </span>
                                )}
                              </span>
                            </Td>
                            <Td
                              label={t("playground.compare.col.tps")}
                              className={NUM_CELL}
                            >
                              <span>
                                {st?.tokensPerSecond !== undefined
                                  ? number(st.tokensPerSecond, 1)
                                  : "—"}
                                {delta(
                                  st?.tokensPerSecond,
                                  first?.tokensPerSecond,
                                  1,
                                ) && (
                                  <span className="ml-1 text-xs text-muted-foreground">
                                    {delta(
                                      st?.tokensPerSecond,
                                      first?.tokensPerSecond,
                                      1,
                                    )}
                                  </span>
                                )}
                              </span>
                            </Td>
                            <Td
                              label={t("playground.compare.col.tokens")}
                              className={NUM_CELL}
                            >
                              {st ? number(st.tokens, 0) : "—"}
                            </Td>
                            <Td
                              label={t("playground.compare.col.cached")}
                              className={NUM_CELL}
                            >
                              {st?.cachedTokens !== undefined
                                ? number(st.cachedTokens, 0)
                                : "—"}
                            </Td>
                            <Td
                              label={t("playground.compare.col.finish")}
                              className="whitespace-nowrap text-center text-xs text-muted-foreground"
                            >
                              {run?.finishReason ?? "—"}
                            </Td>
                          </Tr>
                        );
                      })}
                    </Tbody>
                  </Table>
                )}
                <p
                  className="px-4 pb-3 text-xs text-muted-foreground"
                  data-testid="compare-honesty"
                >
                  {t("playground.compare.honesty")}
                </p>
              </Card>
            )}
        </AgentCompare>
      </div>
    ) : undefined
  ) : undefined;
  const chatMessages: AgentChatMessage[] = compare
    ? []
    : messages.map((m, i) => {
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
        return m.role === "user"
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
              badges: <ReplyStats run={m} now={now} />,
              actions: replyActions(m),
              ...replyProps(m, loading && lastId === m.id, siteIcon),
            };
      });

  const composer: ChatComposerProps = {
    value: draft,
    onChange: (v) => setDraft(stripToolMentions(v, toolItems)),
    onSend: () => void send(),
    onStop: stopRun,
    loading,
    sendDisabled: !canSend || readingImage || (hasImage && !supportsImage),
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
    sourceItems: toolItems,
    selectedSourceIds: toolSelected,
    onSourceToggle: (id, on) => {
      if (id === "web_search") {
        setWebSearch(on);
        writeWebSearchFlag(on);
      } else if (id === "web_fetch") setWebFetch(on);
      else if (id === "code") setCodeTool(on);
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
      sources: t("playground.panel.tools"),
      noSources: t("playground.panel.tools"),
      removeSource: (label) => t("playground.web.removeTool", { label }),
    },
    toolbar: (
      <div className="flex items-center gap-1">
        <IconButton
          icon={<ImagePlus size={15} />}
          label={t("playground.composer.addImage")}
          disabled={loading || !supportsImage}
          onClick={(e) => {
            e.currentTarget.focus();
            setAttachmentOpen(true);
          }}
        />
        <IconButton
          icon={<FileText size={15} />}
          label={t("playground.composer.addDocument")}
          disabled={loading}
          onClick={(e) => {
            e.currentTarget.focus();
            setDocOpen(true);
          }}
        />
      </div>
    ),
  };
  const dockNotices = (
    <>
      {memoryWait > 0 && (
        <p
          className="mb-2 text-xs text-warning"
          role="status"
          data-testid="memory-wait"
        >
          {t("playground.error.memoryWait", { s: memoryWait })}
        </p>
      )}
      {error && (
        <ErrorNote
          className="mb-2"
          message={error.message}
          detail={error.detail}
        />
      )}
      {!supportsImage && hasImage && (
        <p className="mb-2 text-xs text-warning">
          {t("playground.composer.needVision")}
        </p>
      )}
      {!wide && specNote && <div className="mb-2">{specNote}</div>}
      {!wide && !phone && compareSampling && (
        <div className="mb-2">{compareSampling}</div>
      )}
      {!canSend && (
        <div className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-2 text-xs text-muted-foreground">
          <p>
            {engine.phase !== "online"
              ? t(
                  engine.outage.kind === "paused"
                    ? "playground.composer.paused"
                    : isCalm(engine.outage.kind)
                      ? "playground.composer.waiting"
                      : "playground.composer.offline",
                )
              : !supportsChat(chosen) || (compare && !supportsChat(chosenB))
                ? t("playground.composer.notChat")
                : t("playground.composer.notLoaded")}
          </p>
          {engine.phase === "online" &&
            [chosen, ...(compare ? [chosenB] : [])]
              .filter(
                (m, i, all) =>
                  m && !m.loaded && supportsChat(m) && all.indexOf(m) === i,
              )
              .map((m) => (
                <Button
                  key={m!.id}
                  size="sm"
                  variant="secondary"
                  disabled={loadingModels.has(m!.id) || m!.loading}
                  data-testid="load-inline"
                  onClick={() => void loadHere(m!.id)}
                >
                  {loadingModels.has(m!.id) || m!.loading
                    ? t("playground.model.loadingNow", {
                        name: modelLabel(m!.id),
                      })
                    : t("playground.model.loadAction", {
                        name: modelLabel(m!.id),
                        size: sizeGb(m!.size_gb),
                      })}
                </Button>
              ))}
        </div>
      )}
    </>
  );
  const dockFootnote = (
    <p
      role={libraryStored ? undefined : "alert"}
      // wraps on a phone: a note cut in half says nothing
      className={`mt-1.5 text-center text-[11px] ${libraryStored ? "text-muted-foreground" : "text-error"}`}
    >
      {libraryStored
        ? t("playground.composer.note")
        : t("playground.composer.unstored")}
    </p>
  );
  return (
    <section
      className="flex min-h-0 w-full flex-1 flex-col pt-2 xl:flex-row"
      data-testid="playground"
    >
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <div className="max-w-7xl">
          <PageHeader
            className="sr-only"
            title={t("shell.page.playground")}
            description={t("playground.page.desc")}
          />
        </div>
        <AgentChat
          data-testid="playground-chat"
          dockClassName="pb-[max(0.75rem,env(safe-area-inset-bottom),var(--island-clear,0px))]"
          header={header}
          assistantAvatar={<BrandMark size={20} />}
          empty={empty}
          wide={compare}
          jumpToLatestLabel={t("playground.jumpLatest")}
          messages={chatMessages}
          editingId={editingId}
          onEditingChange={setEditingId}
          composer={composer}
          notices={dockNotices}
          footnote={dockFootnote}
        >
          {transcript}
        </AgentChat>
      </div>
      {wide ? (
        <aside
          aria-label={t("playground.composer.params")}
          className="flex min-h-0 w-80 shrink-0 flex-col border-l border-border"
          data-testid="playground-panel"
        >
          <div className="min-h-0 flex-1 overflow-y-auto">{panelBody}</div>
        </aside>
      ) : (
        <Sheet
          open={settings}
          onClose={() => setSettings(false)}
          title={t("playground.composer.params")}
          closeLabel={t("playground.params.close")}
        >
          <div className="-mx-4 -my-2">{panelBody}</div>
        </Sheet>
      )}
      <Dialog open={codeOpen} onOpenChange={setCodeOpen}>
        <DialogContent
          closeLabel={t("playground.code.close")}
          className="max-w-3xl"
        >
          <DialogHeader>
            <DialogTitle>{t("playground.code.title")}</DialogTitle>
            <DialogDescription>
              {t("playground.code.desc", { dialect: DIALECT_LABEL[dialect] })}
              {compare && t("playground.code.compareNote")}
            </DialogDescription>
          </DialogHeader>
          {codeOpen &&
            (() => {
              const code = buildSnippets(codeRequest);
              return (
                <Tabs
                  value={codeTab}
                  onValueChange={(v) => setCodeTab(v as CodeLanguage)}
                >
                  <TabsList>
                    {codeTabs.map((t) => (
                      <TabsTrigger key={t.value} value={t.value}>
                        {t.label}
                      </TabsTrigger>
                    ))}
                  </TabsList>
                  {codeTabs.map((t) => (
                    <TabsContent key={t.value} value={t.value}>
                      <div data-testid={`code-${t.value}`}>
                        <Suspense
                          fallback={
                            <pre className="overflow-auto text-xs">
                              {code.snippets[t.value]}
                            </pre>
                          }
                        >
                          <CodeBlock language={t.language} defaultExpanded>
                            {code.snippets[t.value]}
                          </CodeBlock>
                        </Suspense>
                      </div>
                    </TabsContent>
                  ))}
                  <p className="mt-3 text-xs text-muted-foreground">
                    {t("playground.code.keyNote")}
                    {code.shortened && t("playground.code.shortened")}
                    {dialect === "messages" &&
                      jsonMode === "json" &&
                      t("playground.code.noJson")}
                  </p>
                </Tabs>
              );
            })()}
        </DialogContent>
      </Dialog>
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
            history={library.history}
            stored={libraryStored}
            currentPreset={currentPreset}
            onApplyBuiltin={(id) => {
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
            }}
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
            onBranch={(entry, keep) =>
              edit((x, now) => x.branchInto(now, entry, keep))
            }
            onRenameHistory={(id, title) =>
              edit((x, now) => ({
                ...now,
                history: x.renameHistory(now.history, id, title),
              }))
            }
            onExportConversation={(entry, format) =>
              void transfer().then((x) => x.downloadConversation(entry, format))
            }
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
            onDeleteHistory={(id) =>
              edit((x, now) => ({
                ...now,
                history: x.deleteHistory(now.history, id),
              }))
            }
            onClearHistory={() => updateLibrary({ ...library, history: [] })}
          />
        </Suspense>
      )}
      <Sheet
        open={attachmentOpen}
        onClose={() => setAttachmentOpen(false)}
        title={t("playground.image.title")}
        closeLabel={t("playground.image.close")}
      >
        <FileDropzone
          multiple
          accept="image/png,image/jpeg,image/webp"
          disabled={readingImage}
          label={
            readingImage
              ? t("playground.image.reading")
              : t("playground.image.pick")
          }
          hint={t("playground.image.hint")}
          onFiles={(picked) => void addFiles(picked)}
        />
      </Sheet>
      <Sheet
        open={docOpen}
        onClose={() => setDocOpen(false)}
        title={t("playground.doc.title")}
        closeLabel={t("playground.doc.close")}
      >
        <FileDropzone
          multiple
          accept={DOCUMENT_ACCEPT}
          disabled={readingImage}
          label={
            readingImage
              ? t("playground.doc.reading")
              : t("playground.doc.pick")
          }
          hint={t("playground.doc.hint")}
          onFiles={(picked) => void addFiles(picked)}
        />
      </Sheet>
    </section>
  );
}
