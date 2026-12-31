import { NEW_CHAT_ASKED } from "./new-chat.ts";
import { flushSync } from "react-dom";
import { createPortal } from "react-dom";
import { useSiteIcons } from "./icon-connection";
import { lazyPart } from "./lazy-page";
import {
  memo,
  Suspense,
  useEffect,
  useRef,
  useState,
  type ComponentProps,
  type ReactNode,
} from "react";
import {
  toast,
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbLink,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
  IconButton,
  confirm,
} from "@yuhuanowo/yunui";
import {
  ChatEmptyState,
  ChatMessage,
  GenerationStats,
  type ChatMessageListHandle,
} from "@yuhuanowo/yunui/chat";
import { BrandMark } from "./BrandMark";
import { pairText } from "./pair-text.ts";
import {
  AgentChat,
  type AgentChatEntry,
  type AgentChatMessage,
  type AgentChatStatus,
  type AgentReplyPart,
  type AgentReplyProps,
  type AgentTimelineEntry,
  type UsageModel,
} from "@yuhuanowo/yunui/ai";
import {
  ChatAttachment,
  ChatAttachmentList,
  type ChatComposerProps,
  type ChatComposerTool,
  ReplyNotice,
} from "@yuhuanowo/yunui/chat";
import { PageHeader } from "@yuhuanowo/yunui/patterns";
import {
  BookMarked,
  Code2,
  Columns2,
  Download,
  FileText,
  Folder,
  Gauge,
  Globe,
  Image as ImageIcon,
  Languages,
  Maximize2,
  MessageSquare,
  Minimize2,
  MoreHorizontal,
  RefreshCw,
  ScanText,
  Shield,
  SlidersHorizontal,
  SquarePen,
  Terminal,
  Trash2,
  Wrench,
  X,
  Volume2,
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
import type { McpCall } from "./mcp-entries";
import { loadMcpEntries, mcpEntries } from "./mcp-lazy";
import { useMcpConnectors } from "./use-mcp-connectors";
import { ModelPicker } from "./LazyModelPicker";
import { useCodeOff, useLoadCapabilities } from "./model-capabilities.ts";
import { bytesText } from "./byte-format";
import { UNDO_WINDOW_MS } from "./playground-ui-state";

const UNDO_TOAST_ID = "playground-undo";
import type { CodeLanguage } from "./playground-code";
import { modelFor } from "./default-models.ts";
import { sayGone } from "./default-gone.ts";
import { useEscStop } from "./use-esc-stop.ts";
import { currentCards, useModelCards } from "./model-takes.ts";
import { startCall } from "./live/call.ts";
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
import {
  noteTool,
  runStats,
  thinkTime,
  type RunTiming,
} from "./playground-metrics";
import type { Attached, Mention } from "./chat/attached.ts";
import { asTyped, composed } from "./chat/rewind.ts";
import type { ChatMention } from "@yuhuanowo/yunui/chat";
import type { Named, Roles } from "./chat/Omni";
import type { LibrarySync } from "./library-sync";
import {
  newId,
  sentHistory,
  upsertHistory,
  MAX_BRANCHES,
  BUILTIN_PRESETS,
  THINKING,
  thinkingFields,
  thinkingOf,
  type HistoryBranch,
  type HistoryMessage,
  type HistoryEntry,
  type Library,
  type Preset,
  type Thinking,
} from "./playground-library.ts";
import { readDefault } from "./playground-defaults.ts";
import { chatPrefs } from "./chat-prefs.ts";
import { wireSampling, type Sampling } from "./playground-sampling.ts";
import {
  createSpeaker,
  readSpoken,
  speaks,
  voiceFor,
  writeSpoken,
  type SpokenChoice,
} from "./chat/spoken.ts";
import { formatTokens, usageLabels, usageOf } from "./usage.ts";
import { openConversation } from "./open-chat.ts";
import { useComposerExtras } from "./use-composer-extras.ts";
import { microphoneAvailable } from "./secure-context.ts";
import { t, tr, useLocale, loadStudioMessages } from "./i18n/index.ts";
import type { LiveResult } from "./live/LiveCall";
import { routeHref } from "./route.ts";
import {
  chatListLabels,
  composerLabels,
  foldLabels,
} from "./composer-labels.ts";
import { AnsweredWith } from "./chat/AnsweredWith";
import { FolderLine } from "./chat/FolderLine";
import {
  mergeImage,
  replayItems,
  type GeneratedImage,
} from "./chat/generated-image.ts";
import { spokenText, useReadAloud } from "./use-read-aloud.ts";
import { useLocalStore } from "./local-store.ts";
import { useProjects } from "./project-store.ts";
import {
  NEW_CHAT,
  chatNames,
  chatProjects,
  partOfDay,
  readDraft,
  setChatProject,
  giveChatActions,
  showChatUsage,
  showOpenChat,
  showRunningChat,
  writeDraft,
  type ChatActions,
} from "./chat-notes.ts";
import { useRouteAction } from "./useRouteAction";
import { randomId } from "./secure-context.ts";
const Markdown = lazyPart(() => import("./chat/Answer"));
const GeneratedPicture = lazyPart(() => import("./chat/GeneratedPicture"));
const SpokenVoice = lazyPart(async () => {
  const [module] = await Promise.all([
    import("./voice/SpokenVoice"),
    loadStudioMessages(),
  ]);
  return module;
});
const omni = () => import("./chat/Omni");
const OmniWork = lazyPart(() => omni().then((m) => ({ default: m.OmniWork })));
const OmniPending = lazyPart(() =>
  omni().then((m) => ({ default: m.OmniPending })),
);
const OmniDock = lazyPart(() => omni().then((m) => ({ default: m.OmniDock })));
const SentMedia = lazyPart(() =>
  omni().then((m) => ({ default: m.SentMedia })),
);
const SentSound = lazyPart(() =>
  omni().then((m) => ({ default: m.SentSound })),
);
const PictureMenu = lazyPart(() =>
  omni().then((m) => ({ default: m.PictureMenu })),
);
const PlaygroundCodeDialog = lazyPart(() =>
  import("./PlaygroundCodeDialog").then((m) => ({
    default: m.PlaygroundCodeDialog,
  })),
);
const PlaygroundPicture = lazyPart(() =>
  import("./PlaygroundDrawers").then((m) => ({ default: m.PlaygroundPicture })),
);
const PlaygroundPanel = lazyPart(() => import("./PlaygroundPanel"));
const Translation = lazyPart(() => import("./chat/Translation"));
const ContextMeter = lazyPart(() =>
  import("@yuhuanowo/yunui/ai").then((m) => ({ default: m.ContextMeter })),
);
const UsageDialog = lazyPart(() =>
  import("@yuhuanowo/yunui/ai").then((m) => ({ default: m.UsageDialog })),
);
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
  /** A reply that is sound, as a data URL. */
  sound?: string;
  /** Pictures the model drew for this reply. */
  images?: GeneratedImage[];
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
  /** What the person named with "@": fields of the request, never words. */
  mentions?: Mention[];
  /** How the reply is wanted this time ("shorter"): sent after the prompt, not shown in it. */
  hint?: string;
};
/** More than this many files on one prompt is a mistake, and each is a data URL held in memory. */
const MAX_FILES = 8;
const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"];
/** Ways to ask for the same answer again, in the order they are offered. */
const AGAIN = [
  ["concise", Minimize2],
  ["detailed", Maximize2],
  ["formal", Shield],
  ["casual", MessageSquare],
  ["rephrase", RefreshCw],
  ["english", Languages],
  ["chinese", Languages],
] as const;
const MEDIA =
  /^(audio|video)\/|\.(wav|mp3|m4a|flac|ogg|opus|mp4|mov|m4v|mkv)$/i;
const notify = () =>
  void import("./system-notify.ts").then((x) => x.systemNotify("reply"));
const downloadReply = (text: string) =>
  void import("./save-blob.ts").then((x) =>
    x.saveBlob(
      `yunshu-reply-${new Date().toISOString().slice(0, 10)}.md`,
      new Blob([text], { type: "text/markdown" }),
    ),
  );
type Mode = "chat" | "compare";
/**
 * The versions of one place in the conversation: every list entry is the whole conversation from that place on
 * (an edited prompt with its replies, or a regenerated reply). `at` is the one on screen; its entry is stale until it
 * is switched away from, so the live `messages` stay the single source of truth.
 */
type Branch = { list: Message[][]; at: number };
/** One run per compare column (2 to 4), in column order. */
export type Pair = readonly (Run | null)[];

type ToolAction = {
  icon: ReactNode;
  label: string;
  onClick: () => void;
  disabled?: boolean;
  /** Why it cannot be chosen, under its name. */
  why?: string;
};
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
    thinkMs = thinkTime(run.timing),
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
    <span data-reply-stats="" className="contents">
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
    </span>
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

/** The token view's words and numbers: fetched when a reply is first asked for probabilities. */
let confidence: typeof import("./chat/confidence").confidenceProps | undefined;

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
  if (run.images?.some((i) => i.status === "running"))
    return {
      label: t("playground.image.drawing"),
      phase: "acting",
      active: true,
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
  /** Drawn under the row: what the call produced. */
  after?: AgentReplyPart;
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
  tools.forEach(({ entry, offset, after }, i) => {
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
    if (after) parts.push(after);
  });
  words(reasoning.length, run.content.length);
  return parts;
}
function replyProps(
  run: Run,
  streaming: boolean,
  siteIcon: (domain: string) => string | undefined,
  picture?: (image: GeneratedImage) => ReactNode,
): Omit<AgentReplyProps, "actions" | "className"> {
  const thinkingNow = streaming && !run.content;
  const thinkMs = thinkTime(run.timing);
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
    ...(q.kind !== "code" &&
    q.status !== "searching" &&
    (q.count ?? run.sources?.length)
      ? {
          output: t("playground.web.results", {
            n: q.count ?? run.sources!.length,
          }),
        }
      : {}),
    duration: toolDuration(q),
  }));
  const drawn: ToolAt[] = (run.images ?? []).map((image) => ({
    offset: image.offset,
    entry: {
      kind: "tool" as const,
      id: image.id,
      verb: t(
        image.by === "edit"
          ? "playground.image.editVerb"
          : "playground.image.verb",
      ),
      summary: image.prompt ?? "",
      icon: "image" as const,
      status:
        image.status === "done"
          ? ("done" as const)
          : image.status === "failed"
            ? ("error" as const)
            : streaming
              ? ("running" as const)
              : ("cancelled" as const),
    },
    after: {
      id: `picture-${image.id}`,
      type: "node",
      node: picture?.(image),
    },
  }));
  const tools: ToolAt[] = [
    ...drawn,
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
    emptyText: run.images?.length ? "" : t("playground.reply.noText"),
    renderContent: renderAnswer(run),
    confidence: run.tokens?.length ? confidence?.(run.tokens) : undefined,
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
      // words that may claim a picture stand beside none
      !streaming &&
      run.content &&
      run.images?.length &&
      !run.images.some((i) => i.url)
        ? { reason: "failed", title: t("playground.image.nothingDrawn") }
        : run.finishReason === "length"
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
const IMAGE_FLAG = "yunshu.console.playground.imageTool";
function readFlag(key: string): boolean {
  try {
    return localStorage.getItem(key) !== "0";
  } catch {
    return true;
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
  /** The places in the title bar for the conversation's name and its menu. */
  barTitle: HTMLElement | null;
  barActions: HTMLElement | null;
  /** A conversation was chosen while another page is shown. */
  onShow: () => void;
};
/** Hidden pages are not re-rendered by the engine polls (their own stream still updates them). */
/** Export, import and branching: fetched when the library dialog asks. */
const transfer = () => import("./playground-transfer");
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
  barTitle,
  barActions,
  onShow,
}: PlaygroundProps) {
  const activeRef = useRef(active);
  activeRef.current = active;
  const documentLocale = useLocale();
  const siteIcon = useSiteIcons();
  // A phone: the per-column pickers and sampling fold behind one summary line, the results table becomes cards.
  const phone = !useMinWidth(640);
  const toolsEverOpened = useRef(false);
  const ocrEverOpened = useRef(false);
  const libraryEverOpened = useRef(false);
  const codeEverOpened = useRef(false);
  const settingsEverOpened = useRef(false);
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
    [draft, setDraft] = useState(() => readDraft(NEW_CHAT)),
    [messages, setMessages] = useState<Message[]>([]),
    [loading, setLoading] = useState(false),
    [error, setErrorState] = useState<{
      message: string;
      detail?: string;
    } | null>(null),
    // the parameters sheet: closed at first, then as the viewer left it
    [settings, setSettings] = useState(readParamsFlag),
    [temperature, setTemperature] = useState(0.7),
    [system, setSystem] = useState(""),
    [branches, setBranches] = useState<Record<string, Branch>>({}),
    [editingId, setEditingId] = useState<string | null>(null),
    [maxTokens, setMaxTokens] = useState<number | null>(null),
    [sampling, setSampling] = useState<Sampling>({}),
    [thinking, setThinking] = useState<Thinking>("auto"),
    [jsonMode, setJsonMode] = useState("text"),
    [logprobs, setLogprobs] = useState(false),
    [webSearch, setWebSearch] = useState(readWebSearchFlag), // kept with Settings › General below
    [webFetch, setWebFetch] = useState(false),
    [codeTool, setCodeTool] = useState(false),
    // on unless it was put away for good: the model draws when it judges a picture is asked for
    [imageTool, setImageTool] = useState(() => readFlag(IMAGE_FLAG)),
    [ocrOpen, setOcrOpen] = useState(false),
    [files, setFiles] = useState<Attached[]>([]),
    // the picture the next words change, and whether the picture model still has to be made room for
    [editing, setEditing] = useState<{ url: string; name: string } | null>(
      null,
    ),
    [fitBlocked, setFitBlocked] = useState(false),
    [wantPainter, setWantPainter] = useState(false),
    [capsules, setMentions] = useState<ChatMention[]>([]),
    [named, setNamed] = useState<Named>({
      items: [],
      groups: [],
      problem: "",
    }),
    [goOn, setGoOn] = useState<typeof import("./chat/continue") | null>(null),
    // filled in by the parts that load after the first paint
    [roles, setRoles] = useState<Roles>({
      noTools: false,
      speech: false,
      speechModels: [],
      reader: "",
      redraws: false,
    }),
    [usageOpen, setUsageOpen] = useState(false),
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
  const extras = useComposerExtras<Attached[]>(() => stopRunRef.current());
  const mcp = useMcpConnectors(connection, active);
  const conversationId = useRef(newId());
  /** Each conversation keeps the words that were not sent, and this tab their files. */
  const heldFiles = useRef(new Map<string, Attached[]>());
  // a new chat was asked for and has not opened yet: the box is already its box
  const [leaving, setLeaving] = useState(false);
  const draftKey =
    messages.length && !leaving ? conversationId.current : NEW_CHAT;
  const typed = useRef({ key: draftKey, draft, files });
  typed.current = { key: draftKey, draft, files };
  /** The project a conversation started from; it is its own from the first message on. */
  const nextProject = useRef<string | null>(null);
  const firstWords = useRef<string | null>(null);
  const forProject = useRef<string | null>(null);
  const [projectOfNew, setProjectOfNew] = useState<string | null>(null);
  const placed = useLocalStore(chatProjects);
  const projects = useProjects();
  const atStart = useRef(draft);
  const keepDraft = () => {
    const now = typed.current;
    writeDraft(now.key, now.draft);
    if (now.files.length) heldFiles.current.set(now.key, now.files);
    else heldFiles.current.delete(now.key);
  };
  const showDraft = (key: string) => {
    setDraft(readDraft(key));
    setFiles(heldFiles.current.get(key) ?? []);
  };
  const emptyNow = useRef(() => {});
  emptyNow.current = () => {
    if (typed.current.key === NEW_CHAT) return;
    flushSync(() => {
      keepDraft();
      showDraft(NEW_CHAT);
      setLeaving(true);
    });
  };
  useEffect(() => {
    const asked = () => emptyNow.current();
    // the sidebar's link
    const clicked = (e: MouseEvent) => {
      if (e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      const link = (e.target as Element | null)?.closest?.("a[href]");
      if (link?.getAttribute("href")?.includes("playground?action=new"))
        asked();
    };
    addEventListener(NEW_CHAT_ASKED, asked);
    document.addEventListener("click", clicked, true);
    return () => {
      removeEventListener(NEW_CHAT_ASKED, asked);
      document.removeEventListener("click", clicked, true);
    };
  }, []);
  useEffect(() => {
    const follow = () => setWebSearch(readWebSearchFlag());
    addEventListener("yunshu-web-search", follow);
    return () => removeEventListener("yunshu-web-search", follow);
  }, []);
  useEffect(() => {
    const timer = setTimeout(() => writeDraft(draftKey, draft), 400);
    return () => clearTimeout(timer);
  }, [draft, draftKey]);
  useEffect(() => {
    addEventListener("pagehide", keepDraft);
    return () => removeEventListener("pagehide", keepDraft);
    // reads the refs
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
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
  const stopRunRef = useRef(stopRun);
  stopRunRef.current = stopRun;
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
  useEscStop(
    () => activeRef.current && !!controller.current,
    () => haltRef.current(),
  );
  useEffect(() => {
    if (!active) {
      setLibraryOpen(false);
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
    // one model: the engine loads it for the first message. A compare loads several, so each is asked for.
    runnable = (m: typeof chosen) =>
      engine.phase === "online" &&
      !!m &&
      supportsChat(m) &&
      (!compare || m.loaded),
    canSend = compare
      ? colModels.every((id) => runnable(models.find((m) => m.id === id)))
      : runnable(chosen);
  /** What a reply that has no words yet is waiting for: its model, while the engine loads it. */
  const loadingStatus = (run: Run, status: AgentChatStatus | undefined) => {
    const id = run.model ?? model;
    if (!status || run.content || run.reasoning) return status;
    if (models.find((m) => m.id === id)?.loaded !== false) return status;
    return {
      ...status,
      label: t("playground.model.loadingNow", { name: modelLabel(id) }),
    };
  };
  const listRef = useRef<ChatMessageListHandle>(null);
  /** The message a search of the words asked for, until its conversation is on the page. */
  const goTo = useRef<{ chat: string | null; at: number } | null>(null);
  useEffect(() => {
    const to = goTo.current;
    if (!to || to.chat !== conversationId.current || !messages[to.at]) return;
    // after the list's own move to the newest message
    const timer = setTimeout(() => {
      goTo.current = null;
      listRef.current?.scrollToMessage(messages[to.at]!.id);
    }, 100);
    return () => clearTimeout(timer);
  }, [messages]);
  // `#/playground?action=use&model=<id>`: a request's page opens the Playground on the model that served it.
  useRouteAction("playground", (action, q) => {
    const wanted = q.get("model");
    if (action === "use" && wanted) setModel(wanted);
    // the sidebar's "New chat"
    if (action === "new") {
      nextProject.current = q.get("project");
      leaveFor("new");
      // a project's page starts the conversation with what was typed there
      firstWords.current = q.get("prompt");
    }
    // a conversation found with ⌘K
    if (action === "open") {
      // a search of the words names the message to show
      const at = q.get("message");
      goTo.current = at ? { chat: q.get("chat"), at: Number(at) } : null;
      const entry = libraryRef.current.history.find(
        (h) => h.id === q.get("chat"),
      );
      if (entry) leaveFor(entry);
      else openConversation(connection.baseUrl, q.get("chat"));
    }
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
    if (!model && models.length) {
      const { model: start, gone } = modelFor(
        connection.baseUrl,
        "chat",
        models,
        currentCards(),
      );
      if (gone) sayGone(gone);
      // with no model that can chat there is still one on screen
      else setModel((start ?? models[0]).id);
    }
  }, [model, models]);
  /** The model chosen for new chats; "" leaves the chat's model as it is. */
  const chosenForNew = () =>
    modelFor(connection.baseUrl, "chat", models, currentCards()).model?.id ??
    "";
  const followChosen = useRef(() => {});
  followChosen.current = () => {
    const next = !messages.length && !loading && !compare && chosenForNew();
    if (next) setModel(next);
  };
  useEffect(() => {
    const follow = () => followChosen.current();
    addEventListener("yunshu-chat-model", follow);
    return () => removeEventListener("yunshu-chat-model", follow);
  }, []);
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
  async function addFiles(picked: File[], from?: string) {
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
          if (MEDIA.test(file.type) || MEDIA.test(file.name)) {
            const media = await (
              await import("./chat/media")
            ).mediaAttachment(file);
            if (media) added.push(media);
            else problem ||= t("playground.media.tooBig");
          } else if (IMAGE_TYPES.includes(file.type)) {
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
              ...(from ? { from } : {}),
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
  // The library chunk loads in idle time, so the first open does not wait for it.
  useEffect(() => {
    // and so does the stream reader, so the first send does not wait for it
    const preload = () => {
      void import("./chat/continue").then(setGoOn);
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
  const seen = useRef(new Map<string, Mention>());
  for (const item of named.items) seen.current.set(item.id, item.mention);
  /** What is named, in the order it stands in the words. */
  const mentions = [...capsules]
    .sort((a, b) => a.at - b.at)
    .flatMap((m) => {
      const known = seen.current.get(m.id);
      return known ? [{ ...known, at: m.at }] : [];
    });
  const can = (m: typeof chosen, what: string): boolean =>
    !!m?.input_modalities?.includes(what);
  const supportsImage = compare
      ? colModels.every((id) =>
          can(
            models.find((m) => m.id === id),
            "image",
          ),
        )
      : can(chosen, "image"),
    hears = can(chosen, "audio"),
    ocrModel = roles.reader,
    hasImage =
      files.some((f) => f.kind === "image") ||
      messages.some((m) =>
        m.files?.some((f) => f.kind === "image" && !f.source),
      ),
    columnTemp = (i: number) =>
      (tempMode[i] ?? "shared") === "greedy" ? 0 : temperature;
  const project = projects.find(
    (p) =>
      p.id ===
      (messages.length ? placed[conversationId.current] : projectOfNew),
  );
  // a project's instructions stand before the chat's own
  const instructions = [project?.instructions.trim(), system]
    .filter(Boolean)
    .join("\n\n");
  // the engine draws with its image models; a loaded one first
  const { editor: editModel, drawer: imageModel, noTools } = roles;
  const painter = editing ? editModel : imageModel;
  // a model that speaks can sound its reply while it writes it; such a reply takes no tools
  const [spoken, setSpoken] = useState(readSpoken);
  const chooseSpoken = (next: SpokenChoice) => {
    setSpoken(next);
    writeSpoken(next);
  };
  // subscribed: a quiet engine's feed pushes nothing that would redraw the page when the cards arrive
  const cards = useModelCards(
    connection,
    engine.status?.models,
    engine.phase === "online",
  );
  const voicesHere = cards.get(model)?.voices ?? [];
  const canSpeak = !compare && speaks(chosen, cards.get(model));
  const speaking = canSpeak && spoken.on;
  const voice = voiceFor(
    spoken.voice,
    voicesHere,
    cards.get(model)?.voiceFacts,
  );
  /** The voice a reply of `id` is spoken in; undefined when it is only written. */
  const speakFor = (id: string, history: readonly Message[]) => {
    const card = cards.get(id);
    return !compare &&
      spoken.on &&
      !namedIn(history) &&
      speaks(
        models.find((m) => m.id === id),
        card,
      )
      ? {
          voice: voiceFor(spoken.voice, card?.voices ?? [], card?.voiceFacts),
        }
      : undefined;
  };
  // a page fetch is another format's tool: chosen, it stands for that message instead of drawing
  const drawing =
    imageTool && !!imageModel?.loaded && !noTools && !webFetch && !speaking;
  const watches = can(chosen, "video");
  const videoSound = watches && !!cards.get(model)?.videoSound;
  const mediaUnready = files.some(
    (f) =>
      f.state === "working" ||
      (f.kind === "audio" && !hears && !f.transcript?.trim()) ||
      (f.kind === "video" &&
        !watches &&
        !(supportsImage && f.frames?.length) &&
        !f.transcript?.trim()),
  );
  const startEdit = (url: string, name: string) => {
    setEditing({ url, name });
    setFiles((cur) => cur.filter((f) => f.url !== url));
  };
  const takeHandoff = (h: {
    fresh?: boolean;
    text?: string;
    files?: File[];
    edit?: { url: string; name: string };
  }) => {
    if (h.fresh) leaveFor("new");
    if (h.text)
      setDraft((d) => (d.trim() ? `${d.trimEnd()}\n\n${h.text}` : h.text!));
    if (h.files) void addFiles(h.files);
    if (h.edit) startEdit(h.edit.url, h.edit.name);
  };
  useLoadCapabilities(
    connection,
    models.map((m) => m.id).join("\n"),
    engine.phase === "online",
  );
  const codeOff = useCodeOff(model);
  const running = codeTool && !codeOff;
  /** How sound and video are put into a request: fetched before the first one is sent. */
  const helpers = useRef<typeof import("./chat/attached")>(null);
  /** The request fields of what the last message named; nothing for a message that named no tool. */
  const namedIn = (history: readonly Message[]) =>
    helpers.current?.namedFields(
      [...history].reverse().find((m) => m.role === "user")?.mentions,
    );
  /** The format a request goes out in: drawing, and a chat that holds drawn pictures, need Responses. */
  const wireFor = (history: readonly Message[]): Dialect => {
    const choice = namedIn(history);
    if (choice) return choice.wire;
    // sound comes with Chat Completions only
    if (speaking) return "chat";
    // a tool only one format has brings that format with it
    const wire =
      drawing || history.some((m) => m.images?.length)
        ? "responses"
        : webFetch
          ? "messages"
          : running && dialect === "chat"
            ? "responses"
            : dialect;
    // Messages has no sound and no video
    return wire === "messages" &&
      history.some((m) =>
        m.files?.some(
          (f) =>
            (f.kind === "audio" && !f.transcript?.trim()) ||
            (f.kind === "video" && watches),
        ),
      )
      ? "chat"
      : wire;
  };
  /** Choosing a format puts away the tools it does not have. */
  const chooseDialect = (next: Dialect) => {
    setDialect(next);
    if (next !== "messages") setWebFetch(false);
    if (next === "chat") setCodeTool(false);
  };
  const pictured = messages.some((m) => m.images?.length);
  const wire = wireFor(messages);
  const asked = (m: Message) =>
    m.hint ? `${m.content}\n\n${m.hint}` : m.content;
  /** The tools of a request: what was named, for that message only; else what is switched on, by the model's judgement. */
  const tooling = (history: readonly Message[], via: Dialect) => {
    const choice = namedIn(history);
    if (choice) {
      const { wire: _, mcp: servers, ...fields } = choice;
      return { ...fields, mcp: servers.length ? servers : undefined };
    }
    return {
      ...(webSearch ? { webSearch: true } : {}),
      // Web fetch is a Messages tool; code execution exists on Responses and Messages
      ...(webFetch && via === "messages" ? { webFetch: true } : {}),
      ...(running && via !== "chat" ? { codeInterpreter: true } : {}),
      ...(drawing ? { imageGeneration: { model: imageModel.id } } : {}),
      ...(mcp.chosen.length ? { mcp: mcp.chosen } : {}),
    };
  };
  /** The chat-shaped request for one reply; each dialect maps it to its wire format. */
  function requestBody(
    cfg: { model: string; temperature: number },
    history: Message[],
    mcpReplay?: unknown[],
  ): CompletionBody {
    // the answer to an approval carries items only Responses takes
    const via = mcpReplay ? "responses" : wireFor(history);
    // the engine edits the newest picture it is sent
    const drawnLast = [...history]
      .reverse()
      .find((m) => m.images?.some((i) => i.status === "done"));
    return {
      model: cfg.model,
      messages: [
        ...(instructions ? [{ role: "system", content: instructions }] : []),
        ...history.map((m) => ({
          role: m.role,
          content: m.files?.some((f) => !f.source)
            ? [
                { type: "text" as const, text: asked(m) },
                ...m.files
                  .filter((f) => f.kind === "doc")
                  .map((f) => ({
                    type: "file" as const,
                    file: { filename: f.name, file_data: f.url },
                  })),
                ...m.files
                  .filter((f) => f.kind === "image" && !f.source)
                  .map((f) => ({
                    type: "image_url" as const,
                    image_url: { url: f.url },
                  })),
                ...m.files
                  .filter((f) => f.kind === "audio" || f.kind === "video")
                  .flatMap((f) => {
                    const target = models.find((x) => x.id === cfg.model);
                    return (
                      helpers.current?.mediaParts(
                        f,
                        can(target, "audio"),
                        can(target, "image"),
                        can(target, "video"),
                        !!cards.get(cfg.model)?.videoSound,
                      ) ?? []
                    );
                  }),
              ]
            : asked(m),
          ...(m.images?.length
            ? { items: replayItems(m.images, m === drawnLast) }
            : {}),
        })),
      ],
      temperature: cfg.temperature,
      ...(maxTokens != null ? { max_tokens: maxTokens } : {}),
      ...wireSampling(sampling),
      stream_options: { include_usage: true },
      ...thinkingFields(thinking),
      ...(speakFor(cfg.model, history)
        ? { speak: speakFor(cfg.model, history) }
        : {
            ...(jsonMode === "json"
              ? { response_format: { type: "json_object" as const } }
              : {}),
            ...(logprobs && via === "chat"
              ? { logprobs: true, top_logprobs: 5 }
              : {}),
            ...tooling(history, via),
          }),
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
  /** A title asked for after a first reply; a new message ends it, so it never stands in front of a reply. */
  const titling = useRef<AbortController | null>(null);
  async function nameChat(model: string, question: string, reply: string) {
    const chat = conversationId.current,
      ctl = (titling.current = new AbortController());
    const { askTitle } = await import("./chat-title.ts");
    const named = modelFor(connection.baseUrl, "title", models, currentCards());
    if (named.gone) return sayGone(named.gone);
    const title = await askTitle(
      connection,
      named.model?.id ?? model,
      question,
      reply,
      ctl.signal,
    );
    if (!title || ctl.signal.aborted || !mounted.current) return;
    edit((x, now) => {
      // gone, or named by the person meanwhile: it keeps what it has
      const entry = now.history.find((h) => h.id === chat);
      return entry && !entry.custom
        ? { ...now, history: x.renameHistory(now.history, chat, title) }
        : now;
    });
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
    // the answer to an approval carries items only Responses takes
    helpers.current ??= await import("./chat/attached");
    if (logprobs)
      confidence = (await import("./chat/confidence")).confidenceProps;
    const via = mcpReplay ? "responses" : wireFor(history);
    patch((r) => ({
      ...r,
      timing: { ...timing },
      wantedLogprobs: logprobs && via === "chat",
      structured: jsonMode === "json" && via !== "messages",
    }));
    const [{ createDeltaBatcher }, { mergeMcp }] = await Promise.all([
      import("./delta-batch.ts"),
      import("./mcp-events.ts"),
    ]);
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
    if (mcp.chosen.length || namedIn(history)?.mcp.length)
      await loadMcpEntries();
    const { MemoryBusy, describeStreamError, streamCompletion } =
      await import("./stream");

    const requestId = randomId();
    inflightId.current = requestId;
    // the engine lets a model call again and again: two failed drawings end the reply
    let failedDraws = 0;
    const speaker =
      !mcpReplay && speakFor(cfg.model, history) ? createSpeaker() : null;
    const hush = () => speaker?.stop();
    c.signal.addEventListener("abort", hush, { once: true });
    /** The reply keeps what it was heard to say, to be played again. */
    const keepSound = () => {
      const sound = speaker?.sound();
      if (sound && mounted.current) patch((m) => ({ ...m, sound }));
    };
    const attempt = () =>
      streamCompletion(
        connection,
        requestBody(cfg, history, mcpReplay),
        (delta) => {
          if (!mounted.current) return;
          const t = performance.now();
          if (delta.audio) speaker?.push(delta.audio);
          const said = !!(delta.content || delta.reasoning);
          if (said || delta.search || delta.mcp || delta.image)
            noteTool(timing, t, !said);
          if (said) {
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
                mcp: mergeMcp(m.mcp, {
                  ...call,
                  offset,
                } as McpCall) as McpCall[],
              };
            });
          }
          // Responses: what a paused reply needs to be sent again once the person has answered
          if (mcpItem && via === "responses" && mcp.chosen.length)
            patch((m) => ({
              ...m,
              mcpItems:
                (mcpItem as { type?: string }).type === "reasoning"
                  ? m.mcpItems
                  : [
                      ...(m.mcpItems ?? []),
                      // the picture itself is not sent back
                      (mcpItem as { type?: string }).type ===
                      "image_generation_call"
                        ? { ...(mcpItem as object), result: null }
                        : mcpItem,
                    ],
            }));
          const { image } = delta;
          if (image) {
            batcher.flush();
            if (image.status === "failed" && ++failedDraws === 2) stopRun();
            patch((m) => {
              const known = m.images?.find((i) => i.id === image.id);
              return {
                ...m,
                images: mergeImage(m.images, {
                  ...image,
                  offset: known?.offset ?? {
                    reasoning: m.reasoning?.length ?? 0,
                    content: m.content.length,
                  },
                }),
              };
            });
            const made = imageModel?.id;
            if (image.url && made)
              void import("./chat/keep-image").then((x) =>
                x.keepImage(image, made),
              );
          }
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
        via,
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
      return true;
    } catch (e) {
      batcher.flush();
      timing.endAt = performance.now();
      if (mounted.current) {
        setErrorState(
          failedDraws > 1
            ? { message: t("playground.image.gaveUp") }
            : c.signal.aborted
              ? { message: t("playground.error.stopped") }
              : describeStreamError(e),
        );
        patch((m) => ({ ...m, incomplete: true, timing: { ...timing } }));
      }
    } finally {
      keepSound();
      if (inflightId.current === requestId) inflightId.current = null;
    }
  }
  async function send() {
    const content = extras.compose(draft);
    if (mentions.length) return void sendNamed(content);
    if (editing) return void editPicture(content, editing);
    if (
      mediaUnready ||
      (!content && !files.length) ||
      readingImage ||
      (hasImage && !supportsImage)
    )
      return;
    const held = files;
    const clear = () => {
      writeDraft(draftKey, "");
      heldFiles.current.delete(draftKey);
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
  /** A picture asked of the picture model itself: a change, or a second try. */
  const painting = () => ({
    connection,
    controller,
    setMessages,
    setLoading,
    setError,
    refresh: () => void engine.refresh(),
    mounted,
  });
  async function editPicture(
    words: string,
    source: { url: string; name: string },
  ) {
    if (!words || controller.current || !editModel?.loaded) return;
    writeDraft(draftKey, "");
    setDraft("");
    setEditing(null);
    extras.taken();
    const { editPicture } = await import("./chat/picture-run");
    await editPicture(painting(), {
      words,
      source,
      messages,
      model,
      painter: editModel.id,
      temperature,
    });
  }
  async function redraw(i: number, image: GeneratedImage) {
    if (controller.current) return;
    const { redraw } = await import("./chat/picture-run");
    // making room is the person's choice: the notice over the composer asks
    if (!(await redraw(painting(), messages, i, image, editModel, imageModel)))
      setWantPainter(true);
  }
  async function sendNamed(content: string) {
    if (controller.current || named.problem) return;
    const { sendNamed } = await import("./chat/send-named");
    const lead = draft.length - draft.trimStart().length;
    await sendNamed({
      content,
      mentions: mentions.map((m) => ({
        ...m,
        at: Math.max(0, Math.min(content.length, m.at - lead)),
      })),
      named,
      canSend,
      files,
      messages,
      roles,
      model,
      temperature,
      project: project?.path,
      env: painting(),
      clear: () => {
        setMentions([]);
        writeDraft(draftKey, "");
        heldFiles.current.delete(draftKey);
        setDraft("");
        setFiles([]);
        extras.taken();
      },
      start,
    });
  }
  async function deliver(content: string, attached: Attached[]) {
    const held = content.includes("[[")
      ? [
          ...attached,
          ...(await (
            await import("./chat/mention-run")
          ).namedFiles([], messages, content)),
        ]
      : attached;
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
  async function regenerate(other?: string, hint?: string) {
    if (!canSend || controller.current || compare) return;
    const at = messages.map((m) => m.role).lastIndexOf("user");
    if (at < 0) return;
    // The reply being replaced stays reachable as an earlier version.
    if (messages[at + 1]?.content || messages[at + 1]?.images?.length)
      openBranch(at + 1);
    if (other && other !== model) {
      keepSettings.current = other;
      setModel(other);
    }
    await start(
      { ...messages[at], model: other ?? model, temperature, hint },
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
      const ok = await execute(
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
      if (ok) notify();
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
  /** The conversation goes back to before the prompt at `i`, which stands in the composer again. */
  function rewind(i: number) {
    if (controller.current) return;
    const id = conversationId.current;
    const was = { messages, branches, draft, files, capsules, editing };
    const back = composed(messages, i);
    // the versions of the places that are gone go with them
    const gone = new Set(messages.slice(i).map((_, j) => branchKey(i + j)));
    setMessages(messages.slice(0, i));
    setBranches(
      Object.fromEntries(
        Object.entries(branches).filter(([key]) => !gone.has(key)),
      ),
    );
    setEditingId(null);
    setError("");
    for (const x of back.mentions) seen.current.set(x.id, x);
    setMentions(
      back.mentions.map((x) => ({
        id: x.id,
        label: x.label,
        at: Math.min(x.at ?? 0, back.words.length),
      })),
    );
    setDraft(back.words);
    setFiles(back.files);
    setEditing(back.editing);
    toast.info(t("playground.message.rewound"), undefined, {
      id: UNDO_TOAST_ID,
      duration: UNDO_WINDOW_MS,
      action: {
        label: t("playground.header.undo"),
        onClick: () => {
          if (conversationId.current !== id || controller.current) return;
          setMessages(was.messages);
          setBranches(was.branches);
          setDraft(was.draft);
          setFiles(was.files);
          setMentions(was.capsules);
          setEditing(was.editing);
        },
      },
    });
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
    titling.current?.abort();
    setLoading(true);
    setError("");
    toast.dismiss(UNDO_TOAST_ID);
    let spoken: { id: string; content: string } | undefined;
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
        if (!c.signal.aborted) notify();
      } else {
        const id = randomId(),
          use = user.model || model,
          history = sentHistory([...base, user]);
        setMessages([
          ...base,
          user,
          { id, role: "assistant", content: "", model: use, temperature },
        ]);
        let reply: Run = { content: "", model: use, temperature };
        const ok = await execute(
          c,
          { model: use, temperature },
          history,
          (fn) => {
            reply = fn(reply);
            setMessages((rows) =>
              rows.map((m) => (m.id === id ? { ...m, ...fn(m) } : m)),
            );
          },
        );
        if (ok) {
          notify();
          spoken = { id, content: reply.content };
          if (chatPrefs.get().titles && !base.length && reply.content.trim())
            void nameChat(use, user.content, reply.content);
        }
      }
    } finally {
      if (controller.current === c) {
        controller.current = null;
        if (mounted.current) setLoading(false);
      }
      void engine.refresh();
    }
    return spoken;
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
      dialect: wireFor(compare ? [] : past),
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
    chatNames.set(next.history);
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
          if (!restored && open && !untouched.current.messages) {
            // what was typed while the list was still loading is meant for the chat that comes back
            const early = typed.current.draft;
            const fresh = early && early !== atStart.current;
            restore.current(open);
            if (fresh) {
              writeDraft(NEW_CHAT, atStart.current);
              setDraft(early);
            }
          }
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
    const kept_ = (m: Message) =>
      !!m.content.trim() ||
      !!m.images?.length ||
      !!m.mentions?.length ||
      !!m.sound;
    const done = messages.filter(kept_);
    if (!done.length) return;
    savedAt.current = performance.now();
    const current = libraryRef.current;
    const kept = current.history.find((h) => h.id === conversationId.current);
    // Versions: the one on screen is read from the live messages; the others were stored when switched away from.
    const toStored = (list: Message[]): HistoryMessage[] =>
      list.filter(kept_).map((m) => ({
        id: m.id,
        role: m.role,
        content: m.content,
        ...(m.incomplete || m === running ? { incomplete: true } : {}),
        ...(m.files?.length ? { files: m.files } : {}),
        ...(m.mentions ? { mentions: m.mentions } : {}),
        ...(m.sound ? { sound: m.sound } : {}),
        ...(m.images?.some((i) => i.url || m !== running)
          ? {
              images: m.images
                .filter((i) => i.url || m !== running)
                .map((i) => (i.url ? i : { ...i, status: "failed" as const })),
            }
          : {}),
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
          thinking,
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
    if (!kept && forProject.current)
      setChatProject(conversationId.current, forProject.current);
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
    thinking,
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
    // what waited was written for the chat being left
    extras.drain();
    // an Undo of "New test" offered before this would now write over the resumed conversation
    toast.dismiss(UNDO_TOAST_ID);
    forProject.current = null;
    setProjectOfNew(null);
    keepDraft();
    showDraft(entry.id);
    setEditing(null);
    setMentions([]);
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
      ...(m.images ? { images: m.images } : {}),
      ...(m.mentions ? { mentions: m.mentions } : {}),
      ...(m.sound ? { sound: m.sound } : {}),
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
  // Another chat was asked for while a reply is being written: the reply stops, what it wrote is kept with its own chat,
  // and then the other one opens. It used to do nothing, and the next message went into the chat being left.
  const goingTo = useRef<HistoryEntry | "new" | null>(null);
  const newTestRef = useRef(newTest);
  newTestRef.current = newTest;
  const go = (to: HistoryEntry | "new") =>
    to === "new" ? newTestRef.current() : restore.current(to);
  function leaveFor(to: HistoryEntry | "new") {
    if (!loading) return go(to);
    if (to !== "new" && to.id === conversationId.current) return;
    goingTo.current = to;
    extras.drain();
    stopRun();
  }
  useEffect(() => {
    if (loading || !goingTo.current) return;
    // after this commit's own effects: the stopped reply is saved first
    const timer = setTimeout(() => {
      const to = goingTo.current;
      goingTo.current = null;
      if (to) go(to);
    });
    return () => clearTimeout(timer);
  }, [loading]);
  function newTest() {
    // One chat is one state: messages, its other versions and its place in history leave and return together.
    const id = conversationId.current;
    // what waited was written for the chat being left
    extras.drain();
    if (messages.length || pairPrompt)
      toast.info(t("playground.header.cleared"), undefined, {
        id: UNDO_TOAST_ID,
        duration: UNDO_WINDOW_MS,
        action: {
          label: t("playground.header.undo"),
          onClick: () => {
            conversationId.current = id;
            openConversation(connection.baseUrl, id);
            showDraft(id);
            if (model && !compare) {
              keepSettings.current = model;
              setModel(model);
            }
            setBranches(branches);
            setMessages(messages);
            setPair(pair);
            setPairPrompt(pairPrompt);
          },
        },
      });
    forProject.current = nextProject.current;
    setProjectOfNew(nextProject.current);
    nextProject.current = null;
    keepDraft();
    showDraft(NEW_CHAT);
    setLeaving(false);
    setEditing(null);
    setMentions([]);
    setMessages([]);
    setBranches({});
    setEditingId(null);
    setPair([null, null]);
    setPairPrompt(null);
    setError("");
    conversationId.current = newId();
    openConversation(connection.baseUrl, null);
    const preferred = !compare && chosenForNew();
    if (preferred) setModel(preferred);
  }
  const suggestions = (["a", "b", "c"] as const).map((k) =>
    tr(`playground.empty.example.${k}`),
  );
  // nothing to talk to yet: say so; getting a model is the engine pages' work
  const firstRun =
    engine.phase === "online" && !!engine.status && !models.length;
  const empty = firstRun ? (
    <ChatEmptyState
      avatar={<BrandMark size={44} />}
      title={t("playground.empty.firstTitle")}
      subtitle={t("playground.empty.firstBody")}
      labels={{ suggestions: t("common.suggestions") }}
    />
  ) : (
    <ChatEmptyState
      avatar={<BrandMark size={44} />}
      title={
        compare
          ? t("playground.empty.compareTitle")
          : // i18n-keys: playground.greet.
            tr(`playground.greet.${partOfDay(new Date().getHours())}`)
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
      description: pictured
        ? t("playground.web.fetchNote")
        : t("playground.web.fetchAbout"),
      icon: <Download size={14} />,
      disabled: pictured,
      active: webFetch && wire === "messages",
      onToggle: () => setWebFetch(!webFetch),
    },
    {
      id: "code",
      label: t("playground.web.codeSwitch"),
      description: t(
        codeOff ? "playground.web.codeOff" : "playground.web.codeAbout",
      ),
      icon: <Terminal size={14} />,
      disabled: codeOff,
      active: running,
      onToggle: () => setCodeTool(!codeTool),
    },
    {
      id: "image",
      label: t("playground.image.tool"),
      description: !imageModel
        ? t("playground.image.none")
        : noTools
          ? t("playground.image.noTools")
          : t(
              imageModel.loaded
                ? "playground.image.about"
                : "playground.image.unloaded",
              { name: modelLabel(imageModel.id) },
            ),
      icon: <ImageIcon size={14} />,
      disabled: !imageModel || noTools,
      active: drawing,
      onToggle: () => {
        setImageTool(!imageTool);
        try {
          localStorage.setItem(IMAGE_FLAG, imageTool ? "0" : "1");
        } catch {
          /* a per-viewer convenience */
        }
      },
    },
  ];
  if (canSpeak) {
    if (speaking)
      composerTools.forEach((tool) => {
        tool.disabled = true;
        tool.description = t("playground.speak.noTools");
      });
    // on, its chip is the last: the voice stands right behind it, as part of it
    composerTools[speaking ? "push" : "unshift"]({
      id: "speak",
      label: t("playground.speak.switch"),
      description: t("playground.speak.note"),
      icon: <Volume2 size={14} />,
      active: speaking,
      onToggle: () => chooseSpoken({ ...spoken, on: !spoken.on }),
    });
  }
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
      why: ocrModel ? undefined : t("playground.ocr.unavailableShort"),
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
  // the switch in Settings is the same one
  useEffect(() => {
    if (active) setWebSearch(readWebSearchFlag());
  }, [active]);
  useEffect(() => {
    const read = () => setWebSearch(readWebSearchFlag());
    addEventListener("hashchange", read);
    return () => removeEventListener("hashchange", read);
  }, []);
  /** The conversation a live conversation was started in; null while there is none. */
  /** What was said in the live conversation joins this one. */
  function keepTalk(from: string, { turns, model: by }: LiveResult) {
    if (!turns.length) return;
    // another chat was opened while the conversation was small: its words do not go into that one
    if (from !== conversationId.current)
      return void import("./live/keep-call").then((m) =>
        m.keepCall(connection.baseUrl, by, turns),
      );
    setMessages((rows) => [
      ...rows,
      ...turns.map((x) => ({
        id: randomId(),
        role: x.role,
        content: x.text,
        model: by,
        temperature,
        at: Date.now(),
        ...(x.cut ? { incomplete: true } : {}),
      })),
    ]);
  }
  useEffect(() => {
    const words = firstWords.current;
    if (!words || loading || messages.length) return;
    if (canSend) {
      firstWords.current = null;
      void deliver(words, []);
      return;
    }
    // the page may have just opened and not know its model yet; with none ready the words wait in the composer
    const timer = setTimeout(() => {
      if (firstWords.current !== words) return;
      firstWords.current = null;
      setDraft(words);
    }, 2500);
    return () => clearTimeout(timer);
  }, [loading, messages.length, canSend, projectOfNew]);
  const onScreen = active && messages.length ? conversationId.current : null;
  useEffect(() => showOpenChat(onScreen), [onScreen]);
  useEffect(
    () => showRunningChat(loading ? conversationId.current : null),
    [loading],
  );
  const toggleParams = () => {
    try {
      localStorage.setItem(PARAMS_FLAG, settings ? "0" : "1");
    } catch {
      /* a per-viewer convenience */
    }
    setSettings(!settings);
  };
  const barMenu = (
    <div data-testid="playground-toolbar" className="flex items-center gap-1">
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <IconButton
            size="sm"
            label={t("playground.menu.more")}
            icon={<MoreHorizontal size={16} />}
          />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          {[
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
            ...(phone && messages.length > 0
              ? [
                  {
                    key: "usage",
                    icon: <Gauge size={15} />,
                    label: t("playground.usage.title"),
                    onClick: () => setUsageOpen(true),
                    disabled: false,
                  },
                ]
              : []),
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
          <DropdownMenuSeparator />
          {tools.map((tool) => (
            <DropdownMenuItem
              key={tool.key}
              disabled={tool.disabled}
              data-lines={tool.why ? 2 : undefined}
              onSelect={tool.onClick}
            >
              {tool.icon}
              <span className="flex min-w-0 flex-col items-start">
                {tool.label}
                {tool.why && (
                  <span className="text-xs text-muted-foreground">
                    {tool.why}
                  </span>
                )}
              </span>
            </DropdownMenuItem>
          ))}
          {library.history.length > 0 && (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                className="text-error"
                onSelect={() => void clearHistory()}
              >
                <Trash2 size={15} />
                {t("playground.library.history.clear")}
              </DropdownMenuItem>
            </>
          )}
        </DropdownMenuContent>
      </DropdownMenu>
      <IconButton
        size="sm"
        className="lg:hidden"
        label={t("playground.header.newTest")}
        icon={<SquarePen size={16} />}
        onClick={() => leaveFor("new")}
      />
    </div>
  );
  const header = compare ? (
    <div className="relative z-1 shrink-0">
      <div className="flex flex-wrap items-center gap-2 px-4 pb-2 pt-3 md:px-6">
        <Suspense fallback={<div aria-hidden="true" className="h-8" />}>
          <CompareHeader {...columnProps} phone={phone} />
        </Suspense>
      </div>
    </div>
  ) : null;
  async function clearHistory() {
    const sure = await confirm({
      variant: "danger",
      title: t("playground.library.history.clear"),
      confirmText: t("playground.library.history.clear"),
      cancelText: t("settings.admin.cancel"),
    });
    if (sure) updateLibrary({ ...libraryRef.current, history: [] });
  }
  /** Out of the list, with the way back for as long as the notice stands. */
  function removeChats(ids: string[]) {
    const before = libraryRef.current.history;
    updateLibrary({
      ...libraryRef.current,
      history: before.filter((h) => !ids.includes(h.id)),
    });
    toast.info(t("playground.pick.deleted", { n: ids.length }), undefined, {
      duration: UNDO_WINDOW_MS,
      action: {
        label: t("playground.header.undo"),
        onClick: () => {
          const now = libraryRef.current.history;
          updateLibrary({
            ...libraryRef.current,
            history: [
              ...now,
              ...before.filter(
                (h) => ids.includes(h.id) && !now.some((n) => n.id === h.id),
              ),
            ].sort((a, b) => b.at - a.at),
          });
        },
      },
    });
  }
  const entryOf = (id: string) =>
    libraryRef.current.history.find((h) => h.id === id);
  const chatActions: ChatActions = {
    open: (id) => {
      const entry = entryOf(id);
      if (!entry) return;
      leaveFor(entry);
      if (!active) onShow();
    },
    rename: (id, name) =>
      edit((x, now) => ({
        ...now,
        history: x.renameHistory(now.history, id, name),
      })),
    pin: (id, pinned) =>
      updateLibrary({
        ...libraryRef.current,
        history: libraryRef.current.history.map((h) =>
          h.id === id ? { ...h, pinned } : h,
        ),
      }),
    remove: removeChats,
    branch: (id) => {
      const entry = entryOf(id);
      if (entry)
        edit((x, now) => x.branchInto(now, entry, entry.messages.length));
    },
    export: (id, format) => {
      const entry = entryOf(id);
      if (entry)
        void transfer().then((x) => x.downloadConversation(entry, format));
    },
    saveNote: (id) => {
      const entry = entryOf(id);
      if (entry) void transfer().then((x) => x.saveAsNote(entry));
    },
  };
  const latestActions = useRef(chatActions);
  latestActions.current = chatActions;
  useEffect(() => {
    const call =
      <K extends keyof ChatActions>(key: K) =>
      (...args: Parameters<ChatActions[K]>) =>
        (latestActions.current[key] as (...a: typeof args) => void)(...args);
    giveChatActions({
      open: call("open"),
      rename: call("rename"),
      pin: call("pin"),
      remove: call("remove"),
      branch: call("branch"),
      export: call("export"),
      saveNote: call("saveNote"),
    });
    return () => giveChatActions(null);
  }, []);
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
        dialect={wire}
        setDialect={chooseDialect}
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
  /** "Document · 12 KB": what a file is and how big, read from its data URL. */
  const fileMeta = (f: Attached) => {
    const data = f.url.slice(f.url.indexOf(",") + 1);
    const size = bytesText(Math.floor((data.length * 3) / 4));
    return f.kind === "doc"
      ? `${t("playground.composer.documentMeta")} · ${size}`
      : size;
  };
  /** One file as YunUI's attachment: a picture is a tile that opens. */
  const attachment = (
    f: Attached,
    key: number | string,
    more?: Partial<ComponentProps<typeof ChatAttachment>>,
  ) => (
    <ChatAttachment
      key={key}
      name={f.name}
      {...(f.kind === "image"
        ? {
            size: "lg" as const,
            preview: (
              <img
                src={f.url}
                alt={f.name}
                className="size-full object-cover"
              />
            ),
            onOpen: () => setViewing(f),
            openLabel: t("playground.composer.openImage", { name: f.name }),
          }
        : { meta: fileMeta(f), icon: <FileText size={16} /> })}
      {...more}
    />
  );
  const promptAttachments = (m: Message) => filesOf(m);
  /** Capsules at their places in the words; a conversation kept before places were has them at the start. */
  const namedOn = (m: Message) =>
    m.mentions?.map((x) => ({
      id: x.id,
      label: x.label,
      at: Math.min(x.at ?? 0, m.content.length),
    }));
  const filesOf = (m: Message) =>
    m.files?.length ? (
      <ChatAttachmentList
        label={t("playground.composer.sentFiles")}
        className="mb-1.5"
      >
        {m.files.map((f, i) =>
          f.kind === "audio" || f.kind === "video" ? (
            <Suspense key={i} fallback={null}>
              <SentMedia file={f} connection={connection} engine={engine} />
            </Suspense>
          ) : (
            attachment(f, i, {
              ...(f.kind === "doc"
                ? { "data-testid": "doc-chip" }
                : {
                    actions: (
                      <Suspense fallback={null}>
                        <PictureMenu
                          file={f}
                          connection={connection}
                          engine={engine}
                          onEdit={startEdit}
                        />
                      </Suspense>
                    ),
                  }),
            } as Partial<ComponentProps<typeof ChatAttachment>>)
          ),
        )}
      </ChatAttachmentList>
    ) : undefined;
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
  const otherModels = models.filter((m) => supportsChat(m) && m.id !== model);
  // read by a speech model of this engine
  const speaker = roles.speaker;
  const aloud = useReadAloud(connection);
  /** The bar under an answer: copy, try again (the last one), branch from here. */
  /** A spoken reply, kept with the Studio's speech results. */
  async function keepInWorks(m: Message) {
    const { studioHistory, newId: workId } =
      await import("./studio/studio-history.ts");
    await studioHistory().put({
      id: workId("speech"),
      kind: "speech",
      createdAt: Date.now(),
      title: m.content.slice(0, 200),
      model: m.model ?? model,
      meta: {},
      blob: await (await fetch(m.sound!)).blob(),
    });
    toast.success(t("playground.speak.kept"));
  }
  const replyBar = (m: Message, i: number): AgentChatMessage["actionBar"] => {
    const last = lastId === m.id;
    const retry = !m.content && m.incomplete && last;
    if ((!m.content && !retry && !m.images?.length) || (loading && last))
      return undefined;
    return {
      copy: m.content
        ? { markdown: m.content, text: spokenText(m.content) }
        : undefined,
      onRetry: !last
        ? undefined
        : m.images?.[0]?.by === "edit" && !m.content
          ? () => void redraw(i, m.images![0])
          : (id) => void regenerate(id),
      retryModels:
        last && otherModels.length && !(m.images?.length && !m.content)
          ? otherModels.map((x) => ({
              id: x.id,
              label: modelLabel(x.id),
              hint: x.loaded ? undefined : t("playground.model.notLoadedHint"),
            }))
          : undefined,
      children: <ReplyStats run={m} now={now} brief />,
      // at the last reply a branch would be the whole chat again
      onBranch: last ? undefined : () => branchFrom(i),
      speaking: aloud.id === m.id,
      onReadAloud:
        speaker && m.content
          ? () => void aloud.toggle(m.id, m.content, speaker)
          : undefined,
      more: m.content
        ? [
            ...(goOn
              ?.continueItems(
                { kind: "text", text: m.content },
                {
                  models,
                  cards: goOn.cards(),
                  here: "chat",
                  onTranslate: () =>
                    void import("./chat/translate.ts").then((x) =>
                      x.translate(m.id!, m.content, { connection, models }),
                    ),
                },
              )
              .map((item) => ({
                id: item.id,
                label: item.label,
                icon: item.icon,
                onSelect: item.run,
              })) ?? []),
            {
              id: "download",
              label: t("playground.reply.download"),
              icon: <Download size={14} />,
              onSelect: () => downloadReply(m.content),
            },
            ...(m.sound
              ? [
                  {
                    id: "keep-sound",
                    label: t("playground.speak.keep"),
                    icon: <Volume2 size={14} />,
                    onSelect: () => void keepInWorks(m),
                  },
                ]
              : []),
            ...(last
              ? AGAIN.map(([how, Icon]) => ({
                  id: how,
                  // i18n-keys: playground.again.
                  label: tr(`playground.again.${how}`),
                  icon: <Icon size={14} />,
                  disabled: !canSend || loading,
                  onSelect: () =>
                    void regenerate(
                      undefined,
                      tr(`playground.again.${how}Ask`),
                    ),
                }))
              : []),
          ]
        : undefined,
      disabled: !canSend || loading,
      labels: {
        group: t("work.box.actions"),
        copyFailed: t("work.box.copyFailed"),
        copy: t("playground.reply.copy"),
        copyText: t("playground.reply.copyText"),
        copied: t("playground.reply.copied"),
        retry: t("playground.reply.regenerate"),
        retryWith: t("playground.again.model"),
        branch: t("playground.library.history.branch"),
        more: t("requests.list.moreActions"),
        readAloud: t("playground.reply.readAloud"),
        stopReading: t("playground.reply.stopReading"),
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
                mentions: namedOn(m),
                attachments: promptAttachments(m),
                versions,
                // copy and rewind stand before the pencil and show with it; rewind takes the bar's counterclockwise arrow
                actionBar: {
                  copy: asTyped(m) || undefined,
                  onRetry: () => rewind(i),
                  disabled: loading,
                  quiet: true,
                  labels: {
                    group: t("work.box.actions"),
                    copy: t("common.copy"),
                    copied: t("playground.reply.copied"),
                    copyFailed: t("work.box.copyFailed"),
                    retry: t("playground.message.rewind"),
                  },
                },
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
                name: "Yunshu",
                attachments: m.sound ? (
                  <Suspense fallback={null}>
                    <SentSound src={m.sound} />
                  </Suspense>
                ) : undefined,
                status: loadingStatus(
                  m,
                  replyStatus(m, loading && lastId === m.id, now),
                ),
                badges: (
                  <>
                    <AnsweredWith model={m.model} />
                    {loading && lastId === m.id && (
                      <ReplyStats run={m} now={now} brief />
                    )}
                  </>
                ),
                actionBar: replyBar(m, i),
                onApprove: (id: string) => void answerApproval(i, id, true),
                onReject: (id: string) => void answerApproval(i, id, false),
                ...replyProps(
                  m,
                  loading && lastId === m.id,
                  siteIcon,
                  (image) => (
                    <Suspense fallback={null}>
                      <GeneratedPicture
                        image={image}
                        stopped={!(loading && lastId === m.id)}
                        connection={connection}
                        engine={engine}
                        onOpen={(url) =>
                          setViewing({
                            kind: "image",
                            name: image.prompt ?? "",
                            url,
                          })
                        }
                        onEdit={startEdit}
                        onRetry={
                          loading ? undefined : () => void redraw(i, image)
                        }
                      />
                    </Suspense>
                  ),
                ),
              };
        if (row.role === "assistant")
          row.footer = (
            <>
              {row.footer}
              <Suspense fallback={null}>
                <Translation id={row.id} />
              </Suspense>
            </>
          );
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
  // what each model of this conversation has used
  const usedModels = Object.values(
    messages.reduce<Record<string, UsageModel>>((all, m) => {
      const u = m.role === "assistant" ? m.timing?.usage : undefined;
      if (!u) return all;
      const was = all[m.model];
      all[m.model] = {
        id: m.model,
        name: modelLabel(m.model),
        icon: <LocalModelIcon id={m.model} size={16} />,
        calls: (was?.calls ?? 0) + 1,
        tokens:
          (was?.tokens ?? 0) +
          (u.promptTokens ?? 0) +
          (u.completionTokens ?? 0),
      };
      return all;
    }, {}),
  );
  const allTokens = usedModels.reduce((n, m) => n + (m.tokens ?? 0), 0);
  for (const m of usedModels)
    m.share = allTokens ? ((m.tokens ?? 0) / allTokens) * 100 : 0;
  const usageKey = JSON.stringify([context.context, context.totals]);
  useEffect(() => {
    showChatUsage(
      context.used
        ? {
            ...context.context,
            rows: [
              [t("playground.usage.input"), context.totals.input],
              [t("playground.usage.output"), context.totals.output],
              [t("playground.stat.cached"), context.totals.cacheRead],
            ].map(([label, n]) => ({
              label: String(label),
              value: number(Number(n), 0),
            })),
          }
        : null,
    );
    // the key is the numbers themselves
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [usageKey, documentLocale]);
  // a spoken prompt is a recording on the message: played back, written down or heard as it is
  const [recording, setRecording] = useState(false);
  async function toggleVoice() {
    if (!microphoneAvailable()) {
      // plain HTTP from another device: the same console answers in HTTPS, where the browser gives the microphone
      const { httpsPort, openSecure } = await import("./move-origin.ts");
      const port = await httpsPort();
      toast.error(
        t("playground.composer.voiceInsecure"),
        undefined,
        port
          ? {
              action: {
                label: t("playground.composer.voiceSecure"),
                onClick: () => openSecure(port),
              },
            }
          : undefined,
      );
      return;
    }
    try {
      const { toggleRecording } = await import("./chat/record");
      await toggleRecording(
        setRecording,
        (clip) => void addFiles([clip]),
        t("playground.media.recording"),
      );
    } catch {
      toast.error(t("playground.composer.voiceFailed"));
    }
  }
  const composer: ChatComposerProps = {
    value: draft,
    onChange: setDraft,
    onSend: () => void send(),
    onStop: () => haltRef.current(),
    loading,
    sendWhileLoading: !compare,
    sendDisabled: mentions.length
      ? loading ||
        !!named.problem ||
        mediaUnready ||
        (named.act === "model" ? !canSend : fitBlocked)
      : editing
        ? loading || !draft.trim() || fitBlocked || !editModel?.loaded
        : (!canSend && !loading) ||
          readingImage ||
          (hasImage && !supportsImage) ||
          mediaUnready ||
          (drawing && fitBlocked),
    allowSendEmpty:
      !editing && (files.length > 0 || extras.hasPastes || mentions.length > 0),
    onVoice:
      (roles.speech || hears) && !compare
        ? () => void toggleVoice()
        : undefined,
    recording,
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
            icon: <SlidersHorizontal size={14} />,
            description: t("playground.library.builtin.summary", {
              temperature: fixed(b.temperature, 1),
            }),
          })),
          ...library.presets.map((x) => ({
            id: `saved:${x.id}`,
            label: x.name,
            icon: <BookMarked size={14} />,
            description: t("playground.library.title"),
          })),
          ...suggestions.map((text, i) => ({
            id: `starter:${i}`,
            label: text,
            icon: <MessageSquare size={14} />,
            insertText: text,
          })),
        ],
    // "@": the things that can be called on; "/" stays for commands and templates
    sourceItems: compare ? undefined : named.items,
    sourceGroups: named.groups,
    mentions: compare ? undefined : capsules,
    onMentionsChange: setMentions,
    onCommandSelect: (item) => {
      const [kind, id] = item.id.split(":");
      if (kind === "preset")
        applyBuiltin(id as (typeof BUILTIN_PRESETS)[number]["id"]);
      else if (kind === "saved") {
        const saved = library.presets.find((x) => x.id === id);
        if (saved) applyPreset(saved, saved.name);
      }
    },
    toolbar:
      speaking && !compare ? (
        <Suspense fallback={null}>
          <SpokenVoice
            connection={connection}
            model={model}
            names={voicesHere}
            value={voice}
            onChange={(v) => chooseSpoken({ on: true, voice: v })}
          />
        </Suspense>
      ) : undefined,
    meter: (
      <>
        {/* on a phone the room is the model name's: the usage is in the title bar's menu there */}
        {!phone && context.used > 0 && (
          <Suspense fallback={null}>
            <ContextMeter
              {...context.context}
              labels={usageLabels()}
              formatTokens={formatTokens}
              onOpenDetails={() => setUsageOpen(true)}
            />
          </Suspense>
        )}
        {!compare && (
          <ModelPicker
            variant="ghost"
            size="sm"
            align="end"
            label={t("playground.model.testModel")}
            models={models.filter((m) => supportsChat(m))}
            value={model}
            disabled={loading}
            unavailable={
              engine.phase !== "online" && isCalm(engine.outage.kind)
                ? t(
                    engine.outage.kind === "paused"
                      ? "models.picker.paused"
                      : "models.picker.waiting",
                  )
                : undefined
            }
            onChange={(id) => {
              setModel(id);
              pickModel(id);
            }}
          />
        )}
      </>
    ),
    minRows: 1,
    // the round button starts a live conversation while there is nothing to send
    onCall:
      compare || loading
        ? undefined
        : () => {
            const from = conversationId.current;
            startCall({
              page: "playground",
              prefer: model,
              system,
              context: messages
                .filter((m) => m.content.trim())
                .slice(-20)
                .map((m) => ({ role: m.role, text: m.content.slice(-4000) })),
              onClose: (result) => keepTalk(from, result),
            });
          },
    onFiles: compare ? undefined : pickFiles,
    onEditLast: () => {
      const last = [...messages].reverse().find((m) => m.role === "user");
      if (last && !loading && canSend && !compare) setEditingId(last.id);
    },
    tools: composerTools,
    connectors: compare ? undefined : mcp.connectors,
    // one picker for pictures and documents; a model that cannot see takes no pictures
    attach: compare
      ? undefined
      : {
          accept: [
            ...(supportsImage || drawing ? IMAGE_TYPES : []),
            DOCUMENT_ACCEPT,
            "audio/*,video/*",
          ].join(","),
        },
    effort: {
      label: t("playground.params.thinking"),
      value: thinking,
      options: THINKING.map((v) => ({
        // "on" was kept before there were levels: it stands where "medium" does
        value: v === "medium" && thinking === "on" ? "on" : v,
        // i18n-keys: playground.params.effort.
        label: tr(`playground.params.effort.${v}`),
      })),
      onChange: (v) => setThinking(thinkingOf(v)),
    },
    attachments:
      files.length || editing || named.source ? (
        <div className="flex w-full min-w-0 flex-col gap-2">
          <Suspense fallback={null}>
            <OmniPending
              connection={connection}
              engine={engine}
              files={files}
              setFiles={setFiles}
              reach={{ hears, sees: supportsImage, watches, videoSound }}
              editing={editing}
              roles={roles}
              onCancelEdit={() => setEditing(null)}
              source={named.source}
            />
          </Suspense>
          {files.some((f) => f.kind === "image" || f.kind === "doc") && (
            <ChatAttachmentList label={t("playground.composer.pendingFiles")}>
              {files.map((f, i) =>
                f.kind === "audio" || f.kind === "video"
                  ? null
                  : attachment(f, `${f.name}-${i}`, {
                      "data-testid":
                        f.kind === "image" ? "image-pending" : "doc-pending",
                      status: readingImage ? "loading" : "idle",
                      actions: (
                        <IconButton
                          size="xs"
                          icon={<X size={13} />}
                          label={
                            f.kind === "image"
                              ? t("playground.composer.removeImage")
                              : t("playground.composer.removeDocument")
                          }
                          disabled={loading}
                          onClick={() =>
                            setFiles((cur) => cur.filter((_, j) => j !== i))
                          }
                        />
                      ),
                    } as Partial<ComponentProps<typeof ChatAttachment>>),
              )}
            </ChatAttachmentList>
          )}
        </div>
      ) : undefined,
    placeholder: t(
      editing
        ? "playground.edit.placeholder"
        : "playground.composer.placeholder",
    ),
    labels: {
      ...composerLabels(),
      send: t("playground.composer.send"),
      call: t("playground.composer.live"),
      stop: t("playground.composer.stop"),
      drop: t("playground.composer.drop"),
      attach: t("playground.composer.addFiles"),
      sources: t("playground.notes.sources"),
      sourcesButton: t("playground.notes.sources"),
      noSources: t("playground.notes.none"),
      noMatchingSources: t("playground.mention.noMatch"),
      sendNow: t("playground.queue.sendNow"),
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
            reason="offline"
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
          onRetry={
            !compare &&
            canSend &&
            !loading &&
            messages.at(-1)?.incomplete &&
            error.message !== t("playground.error.stopped")
              ? () => void regenerate()
              : undefined
          }
          labels={{
            dismiss: t("playground.error.dismiss"),
            retry: t("playground.error.retry"),
          }}
        />
      )}
      <Suspense fallback={null}>
        <OmniDock
          connection={connection}
          engine={engine}
          painter={named.act === "edit" ? editModel : (painter ?? imageModel)}
          answering={drawing && !editing ? model : ""}
          wanted={
            drawing ||
            !!editing ||
            wantPainter ||
            named.act === "draw" ||
            named.act === "edit"
          }
          problem={named.problem}
          words={draft}
          offer={
            drawing && !editing && editModel && draft.trim()
              ? { files, rows: messages }
              : undefined
          }
          unheard={
            !hears &&
            messages.some((m) =>
              m.files?.some((f) => f.kind === "audio" && !f.transcript?.trim()),
            )
          }
          onBlock={setFitBlocked}
          onOff={() => {
            setWantPainter(false);
            if (editing) setEditing(null);
            else setImageTool(false);
          }}
          onEdit={startEdit}
        />
      </Suspense>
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
      {!canSend &&
        !firstRun &&
        (engine.phase !== "online" || !toLoad.length) && (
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
      {engine.phase === "online" &&
        toLoad.map((m) => {
          const busy = loadingModels.has(m.id) || !!m.loading;
          return (
            <div key={m.id} data-testid="load-inline">
              <ReplyNotice
                placement="dock"
                className="mb-2"
                // loading, or not loaded yet, is no error: amber, not red
                reason="offline"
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
    <p role="alert" className="mt-1.5 text-center text-xs text-error">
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
      {active &&
        barTitle &&
        createPortal(
          <>
            {project ? (
              <Breadcrumb className="min-w-0">
                <BreadcrumbList className="flex-nowrap">
                  <BreadcrumbItem className="min-w-0 max-w-40 shrink-0">
                    <BreadcrumbLink
                      href={routeHref("projects", { id: project.id })}
                      className="min-w-0"
                      data-testid="chat-project"
                    >
                      <span className="flex min-w-0 items-center gap-1">
                        <Folder size={13} className="shrink-0" aria-hidden />
                        <span className="truncate">{project.name}</span>
                      </span>
                    </BreadcrumbLink>
                  </BreadcrumbItem>
                  <BreadcrumbSeparator />
                  <BreadcrumbItem className="min-w-0">
                    <BreadcrumbPage
                      className="truncate"
                      title={title}
                      data-testid="chat-title"
                    >
                      {title}
                    </BreadcrumbPage>
                  </BreadcrumbItem>
                </BreadcrumbList>
              </Breadcrumb>
            ) : (
              <span
                className="truncate text-ui font-medium"
                title={title}
                data-testid="chat-title"
              >
                {title}
              </span>
            )}
          </>,
          barTitle,
        )}
      {active && barActions && createPortal(barMenu, barActions)}
      <Suspense fallback={null}>
        <OmniWork
          connection={connection}
          engine={engine}
          model={model}
          hears={hears}
          heardVideo={videoSound}
          files={files}
          setFiles={setFiles}
          onRoles={setRoles}
          messages={messages}
          mentions={mentions}
          words={draft}
          codeOff={codeOff}
          onNamed={setNamed}
          onHandoff={takeHandoff}
        />
      </Suspense>
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <AgentChat
          data-testid="playground-chat"
          listRef={listRef}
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
            turnNavigation: true,
            labels: {
              ...chatListLabels(),
              quote: t("playground.message.quote"),
            },
          }}
          foldLabels={foldLabels()}
          messages={chatMessages}
          editingId={editingId}
          onEditingChange={setEditingId}
          composer={composer}
          notices={dockNotices}
          footnote={
            compare ? undefined : (
              <>
                <FolderLine
                  choices={projects.map((p) => ({
                    id: p.id,
                    name: p.name,
                    path: p.path,
                  }))}
                  none={t("playground.folder.none")}
                  value={project?.id}
                  branch={project?.branch}
                  onChange={(id) => {
                    // before the first message there is no conversation to put anywhere yet
                    if (messages.length)
                      setChatProject(conversationId.current, id);
                    else {
                      forProject.current = id;
                      setProjectOfNew(id);
                    }
                  }}
                  onNew={() => {
                    location.hash = routeHref("projects", { action: "new" });
                  }}
                />
                {!libraryStored && dockFootnote}
              </>
            )
          }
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
            models={usedModels}
            labels={usageLabels()}
            formatTokens={formatTokens}
          />
        </Suspense>
      )}
      {viewing && (
        <Suspense fallback={null}>
          <PlaygroundPicture
            messages={messages}
            picture={viewing}
            onAt={setViewing}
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
            dialect={wire}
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
