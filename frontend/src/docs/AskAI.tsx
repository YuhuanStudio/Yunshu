import { lazyPart } from "../lazy-page";
// # Upstream (inspired): YuhuanStudio/Yunxin 6d671e87871b, Apache-2.0;
// frontend/src/components/docs/ai-search.tsx. UX reference; independent local transport.
import { Suspense, useEffect, useRef, useState } from "react";
import {
  Button,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  IconButton,
} from "@yuhuanowo/yunui";
import { BrandMark } from "../BrandMark";
import type { Connection } from "../api";
import { t, tr, useLocale } from "../i18n";
import { docHref } from "./links";
import {
  docsRequest,
  makeTabId,
  readAskStream,
  type AskState,
  type ChatMessage,
  type Source,
} from "./ask-api";
import {
  ChatEmptyState,
  ChatHeader,
  type ChatComposerProps,
} from "@yuhuanowo/yunui/chat";
import { SquarePen } from "lucide-react";
import { useComposerExtras } from "../use-composer-extras";
import { AgentChat, type AgentChatMessage } from "@yuhuanowo/yunui/ai";

const Markdown = lazyPart(() =>
  import("@yuhuanowo/yunui/content").then((m) => ({
    default: m.MarkdownRenderer,
  })),
);
type Turn = {
  question: string;
  answer: string;
  id?: string;
  sources: Source[];
  feedback?: "good" | "bad";
  complete?: boolean;
};
const errorKey = (code: string) => {
  const known = [
    "measurement_paused",
    "no_engine",
    "no_model",
    "question_too_long",
    "history_too_long",
    "ask_in_flight",
    "context_too_small",
    "docs_index_missing",
    "history_disabled",
    "stream_incomplete",
    "auth_required",
  ];
  return known.includes(code) ? code : "engine_error";
};

export default function AskAI({
  open,
  onClose,
  connection,
  initialQuestion,
  variant = "dialog",
}: {
  open: boolean;
  onClose: () => void;
  connection: Connection;
  initialQuestion: string;
  /** `panel` renders the conversation bare, to dock it (fumadocs `aiChat.panel`); the host owns its frame. */
  variant?: "dialog" | "panel";
}) {
  const locale = useLocale();
  const [input, setInput] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [state, setState] = useState<AskState | null>(null);
  const [error, setError] = useState("");
  const [running, setRunning] = useState(false);
  const [retry, setRetry] = useState(0);
  const controller = useRef<AbortController | null>(null);
  const extras = useComposerExtras<null>();
  const [tabId] = useState(makeTabId);
  const stop = () => controller.current?.abort();
  useEffect(
    () => () => {
      controller.current?.abort();
    },
    [],
  );
  useEffect(() => {
    stop();
    setTurns([]);
    setError("");
    setState(null);
  }, [locale, connection.baseUrl, connection.token]);
  useEffect(() => {
    if (open && initialQuestion) setInput(initialQuestion);
  }, [open, initialQuestion]);
  useEffect(() => {
    if (!open) {
      stop();
      return;
    }
    const abort = new AbortController();
    docsRequest(connection, "state", undefined, abort.signal)
      .then((r) => r.json())
      .then(setState)
      .catch((e) => {
        if (!abort.signal.aborted) setError(errorKey(e.message));
      });
    return () => abort.abort();
  }, [open, retry, locale, connection.baseUrl, connection.token]);

  // a source is a link in the docs behind the dialog: following one closes it
  useEffect(() => {
    if (!open || variant !== "dialog") return;
    const leave = () => onClose();
    window.addEventListener("hashchange", leave);
    return () => window.removeEventListener("hashchange", leave);
  }, [open, variant, onClose]);
  useEffect(() => {
    if (running || !state?.ready || controller.current) return;
    const head = extras.next();
    if (head) void send(head.text);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, state?.ready, extras.queue]);

  async function send(question: string) {
    if (!question || controller.current || !state?.ready) return;
    const abort = new AbortController();
    controller.current = abort;
    setRunning(true);
    setError("");
    const at = turns.length;
    const history: ChatMessage[] = turns
      .filter((turn) => turn.complete)
      .flatMap((turn) => [
        { role: "user" as const, content: turn.question },
        {
          role: "assistant" as const,
          content: turn.answer.slice(0, state.question),
        },
      ])
      .slice(-(state.history || 1));
    if (!state.history) history.length = 0;
    setTurns((old) => [...old, { question, answer: "", sources: [] }]);
    const update = (fn: (turn: Turn) => Turn) =>
      setTurns((old) => old.map((turn, i) => (i === at ? fn(turn) : turn)));
    try {
      const response = await docsRequest(
        connection,
        "ask",
        { question, language: locale, tab_id: tabId, history },
        abort.signal,
      );
      await readAskStream(response, (event) => {
        if (abort.signal.aborted) return;
        if (event.type === "sources")
          update((turn) => ({ ...turn, id: event.id, sources: event.sources }));
        if (event.type === "token")
          update((turn) => ({ ...turn, answer: turn.answer + event.text }));
        if (event.type === "done")
          update((turn) => ({ ...turn, complete: true }));
      });
    } catch (e) {
      if (!abort.signal.aborted)
        setError(errorKey(e instanceof Error ? e.message : "engine_error"));
    } finally {
      if (controller.current === abort) {
        controller.current = null;
        setRunning(false);
      }
    }
  }
  async function feedback(turn: Turn, opinion: "good" | "bad") {
    if (!turn.id) return;
    try {
      await docsRequest(connection, "feedback", { ask_id: turn.id, opinion });
      setTurns((old) =>
        old.map((item) =>
          item.id === turn.id ? { ...item, feedback: opinion } : item,
        ),
      );
    } catch (e) {
      setError(errorKey(e instanceof Error ? e.message : "engine_error"));
    }
  }
  const unavailable =
    state && !state.ready ? errorKey(state.code ?? "no_engine") : null;
  const limit = state?.question ?? 2000;
  const dockNotices = (
    <>
      {unavailable && (
        <div
          role="status"
          className="mb-2 rounded-xl border border-border bg-(--bg-elevated) p-3 text-sm"
        >
          <p>{tr(`docs.ask.error.${unavailable}`)}</p>
          {["no_engine", "no_model"].includes(unavailable) && (
            <pre className="mt-2 overflow-x-auto">
              <code>
                {state?.command ?? "yunshu serve -m /path/to/mlx-model"}
              </code>
            </pre>
          )}
        </div>
      )}
      {error && (
        <p role="alert" className="mb-2 text-sm text-destructive">
          {tr(`docs.ask.error.${error}`)}
        </p>
      )}
      {(unavailable || error) && (
        <Button
          size="sm"
          variant="outline"
          className="mb-2"
          disabled={running}
          onClick={() => {
            setError("");
            setRetry((v) => v + 1);
          }}
        >
          {t("docs.ask.retry")}
        </Button>
      )}
    </>
  );
  const dockFootnote = (
    <p className="mt-1.5 text-center text-[11px] text-muted-foreground">
      {t("docs.ask.disclaimer")}
    </p>
  );
  const composer: ChatComposerProps = {
    value: input,
    onChange: (value) => setInput(value.slice(0, limit)),
    onSend: () => {
      const question = extras.compose(input).slice(0, limit);
      if (!question || !state?.ready) return;
      extras.taken();
      setInput("");
      if (running) extras.wait(question, null);
      else void send(question);
    },
    onStop: () => {
      const waiting = extras.drain().map((q) => q.text);
      if (waiting.length)
        setInput((d) => [...waiting, d].filter(Boolean).join("\n\n"));
      stop();
    },
    loading: running,
    disabled: !state?.ready,
    sendDisabled: !state?.ready || (!input.trim() && !extras.hasPastes),
    minRows: 1,
    sendWhileLoading: true,
    allowSendEmpty: extras.hasPastes,
    queue: extras.queueProps,
    longPaste: extras.longPaste,
    quote: extras.quoteProps,
    placeholder: t("docs.ask.placeholder"),
    labels: { send: t("docs.ask.send"), stop: t("docs.ask.stop") },
  };
  const askMessages: AgentChatMessage[] = turns.flatMap((turn, i) => {
    const last = running && i === turns.length - 1;
    return [
      { id: `q${i}`, role: "user" as const, content: turn.question },
      {
        id: `a${i}`,
        role: "assistant" as const,
        name: t("docs.ask.title"),
        status:
          last && !turn.answer
            ? { label: t("docs.ask.waiting"), phase: "thinking" as const }
            : undefined,
        content: turn.answer,
        streaming: last,
        renderContent: (
          text: string,
          { streaming }: { streaming: boolean },
        ) => (
          <div
            className="min-w-0 overflow-x-auto"
            data-testid="docs-ask-answer"
          >
            <Suspense fallback={<p className="whitespace-pre-wrap">{text}</p>}>
              <Markdown content={text} streaming={streaming} />
            </Suspense>
          </div>
        ),
        actionBar: turn.answer
          ? {
              copy: turn.answer,
              // thumbs once the answer is whole; a rating cannot be taken back
              rating:
                turn.feedback === "good"
                  ? ("up" as const)
                  : turn.feedback === "bad"
                    ? ("down" as const)
                    : null,
              onRate: turn.complete
                ? (rating) => {
                    if (rating)
                      void feedback(turn, rating === "up" ? "good" : "bad");
                  }
                : undefined,
              labels: {
                copy: t("docs.ask.copy"),
                up: t("docs.ask.good"),
                down: t("docs.ask.bad"),
              },
              quiet: false,
            }
          : undefined,
        sources: turn.sources.length
          ? turn.sources.map((source) => ({
              id: source.id,
              name: source.heading
                ? `${source.title} · ${source.heading}`
                : source.title,
              href: docHref(source.slug, source.anchor),
            }))
          : undefined,
        // a source is a link in the docs behind the dialog: choosing one closes it, also when it is this page
        onSourceSelect: variant === "dialog" ? () => onClose() : undefined,
        sourcesLabels: {
          summary: t("playground.web.sourceSummary", {
            n: turn.sources.length,
          }),
        },
      },
    ];
  });
  const panel = variant === "panel";
  const body = (
    <>
      <ChatHeader
        className="pr-12 max-sm:min-h-0"
        actions={
          <IconButton
            size="sm"
            label={t("docs.ask.clear")}
            disabled={running || !turns.length}
            icon={<SquarePen size={16} />}
            onClick={() => {
              setTurns([]);
              setError("");
            }}
          />
        }
        left={
          <div className="min-w-0">
            {panel ? (
              <h2 className="flex items-center gap-2 text-base font-semibold">
                <BrandMark size={18} />
                {t("docs.ask.title")}
              </h2>
            ) : (
              <DialogTitle className="flex items-center gap-2 text-base font-semibold">
                <BrandMark size={18} />
                {t("docs.ask.title")}
              </DialogTitle>
            )}
            {panel ? (
              <p className="text-xs text-muted-foreground">
                {t("docs.ask.subtitle")}
              </p>
            ) : (
              <DialogDescription className="text-xs">
                {t("docs.ask.subtitle")}
              </DialogDescription>
            )}
          </div>
        }
      />
      <AgentChat
        liftEmpty={panel}
        jumpToLatestLabel={t("playground.jumpLatest")}
        assistantAvatar={<BrandMark size={20} />}
        empty={
          <ChatEmptyState
            title={t("docs.ask.welcome")}
            subtitle={t("docs.ask.local")}
            suggestions={["start", "models", "api"].map((key) =>
              tr(`docs.ask.suggestion.${key}`),
            )}
            onSuggest={(text) => void send(text)}
            disabled={!state?.ready || running}
            labels={{ suggestions: t("playground.empty.examples") }}
          />
        }
        list={{
          onQuote: extras.onQuote,
          labels: { quote: t("playground.message.quote") },
        }}
        messages={askMessages}
        composer={composer}
        notices={dockNotices}
        footnote={dockFootnote}
      />
    </>
  );
  if (panel)
    return (
      <div
        className="flex h-full min-h-0 flex-col"
        data-testid="docs-ask"
        hidden={!open}
      >
        {body}
      </div>
    );
  return (
    <Dialog
      open={open}
      onOpenChange={(value) => {
        if (!value) {
          stop();
          onClose();
        }
      }}
    >
      <DialogContent
        className="flex max-h-[min(36rem,90dvh)] max-w-lg flex-col gap-0 overflow-hidden p-0 max-sm:max-h-[calc(100dvh-1rem)] max-sm:w-[calc(100%-1rem)]"
        data-testid="docs-ask"
      >
        {body}
      </DialogContent>
    </Dialog>
  );
}
