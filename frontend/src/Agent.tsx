import { createPortal } from "react-dom";
import {
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  Alert,
  CopyField,
  IconButton,
  Picker,
  SegmentedTray,
} from "@yuhuanowo/yunui";
import { AgentChat, type AgentChatMessage } from "@yuhuanowo/yunui/ai";
import { ChatEmptyState, GenerationStats } from "@yuhuanowo/yunui/chat";
import {
  Hand,
  ShieldCheck,
  SquarePen,
  X,
  Compass,
  Hammer,
  Infinity as InfinityIcon,
} from "lucide-react";
import { BrandMark } from "./BrandMark";
import { lazyPart } from "./lazy-page";
import { ModelPicker } from "./LazyModelPicker";
import { copyLabels } from "./copy-labels.ts";
import { number } from "./i18n/format.ts";
import { runsAlone, supportsChat, type Model } from "./ui";
import { Details } from "./Details";
import {
  chatListLabels,
  composerLabels,
  foldLabels,
} from "./composer-labels.ts";
import { FolderLine } from "./chat/FolderLine";
import { t, useLocale } from "./i18n/index.ts";
import {
  answerApproval,
  cancelSession,
  closeSession,
  createSession,
  followSession,
  listHarnesses,
  listProjects,
  listSessions,
  sendMessage,
  type Harness,
  type Project,
  type SessionSummary,
} from "./agent/api.ts";
import { notYet } from "./not-yet.ts";
import { useComposerExtras } from "./use-composer-extras.ts";
import { timelineEntries } from "./agent/timeline.ts";
import { initialView, reduce, type SessionView } from "./agent/view.ts";
import type { Connection } from "./api";

const Markdown = lazyPart(() => import("./chat/AnswerMarkdown"));
const AgentSessions = lazyPart(() => import("./AgentSessions"));

const RUNNING = new Set(["running", "waiting_approval"]);

/** The embedded coding agent: an open harness (opencode, pi, Codex, dsh) working in one project, in YunUI's AgentChat. */
export function Agent({
  connection,
  chatSlot,
  barTitle,
  barActions,
  models = [],
}: {
  connection: Connection;
  /** The engine's models: the agent works with the one chosen here. */
  models?: readonly Model[];
  /** Its sessions stand in the sidebar, its name and buttons in the title bar. */
  chatSlot: HTMLElement | null;
  barTitle: HTMLElement | null;
  barActions: HTMLElement | null;
}) {
  useLocale();
  const [harnesses, setHarnesses] = useState<Harness[]>([]);
  const [projects, setProjects] = useState<Project[]>([]);
  const [configured, setConfigured] = useState<string[]>([]);
  const [harness, setHarness] = useState("");
  const [project, setProject] = useState("");
  const [autoEdits, setAutoEdits] = useState(false);
  const [picked, setModel] = useState("");
  const chatModels = models.filter((m) => supportsChat(m) && runsAlone(m));
  // what is shown is what is sent; the first loaded one unless another was chosen
  const model =
    picked || (chatModels.find((m) => m.loaded) ?? chatModels[0])?.id || "";
  const [session, setSession] = useState<SessionSummary | null>(null);
  const [view, setView] = useState<SessionView>(initialView);
  const [draft, setDraft] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const lastSeq = useRef(0);
  const extras = useComposerExtras<null>();

  // What can be started: harnesses found, projects inside the configured roots, and sessions already running (another device's).
  useEffect(() => {
    const ctl = new AbortController();
    (async () => {
      try {
        const [h, p, s] = await Promise.all([
          listHarnesses(connection, ctl.signal),
          listProjects(connection, ctl.signal),
          listSessions(connection, ctl.signal),
        ]);
        setHarnesses(h.data);
        setProjects(p.projects);
        setConfigured(p.configured);
        setHarness(
          (cur) =>
            cur ||
            (h.data.find((x) => x.installed)?.harness ??
              h.data[0]?.harness ??
              ""),
        );
        setProject(
          (cur) => cur || (p.projects[1] ?? p.projects[0])?.path || "",
        );
        setSessions(s.data.filter((x) => x.state !== "closed"));
        const live = s.data.find((x) => x.state !== "closed");
        if (live) setSession((cur) => cur ?? live);
      } catch (e) {
        if (!ctl.signal.aborted)
          setProblem(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => ctl.abort();
  }, [connection]);

  // Follow the session's events from the last one seen; reconnect when the stream drops.
  const sid = session?.id;
  useEffect(() => {
    if (!sid) return;
    lastSeq.current = 0;
    setView(initialView());
    const ctl = new AbortController();
    (async () => {
      while (!ctl.signal.aborted) {
        try {
          await followSession(
            connection,
            sid,
            lastSeq.current,
            (ev) => {
              lastSeq.current = Math.max(lastSeq.current, ev.seq);
              setView((v) => reduce(v, ev));
            },
            ctl.signal,
          );
          if (ctl.signal.aborted) return;
        } catch {
          if (ctl.signal.aborted) return;
        }
        await new Promise((r) => setTimeout(r, 1000));
      }
    })();
    return () => ctl.abort();
  }, [connection, sid]);

  const fail = useCallback(
    (e: unknown) => setProblem(e instanceof Error ? e.message : String(e)),
    [],
  );

  /** The first message starts the session: there is nothing to press before typing. */
  async function start(text: string) {
    setStarting(true);
    setProblem(null);
    try {
      const made = await createSession(connection, {
        harness,
        project,
        model: model || undefined,
        auto_approve_edits: autoEdits,
      });
      setSession(made);
      setSessions((all) => [made, ...all.filter((x) => x.id !== made.id)]);
      await sendMessage(connection, made.id, text);
    } catch (e) {
      setDraft(text);
      fail(e);
    } finally {
      setStarting(false);
    }
  }
  async function end(id: string) {
    try {
      await closeSession(connection, id);
    } catch (e) {
      fail(e);
    }
    setSessions((all) => all.filter((x) => x.id !== id));
    if (session?.id === id) {
      setSession(null);
      setView(initialView());
    }
  }
  const answer = (id: string, decision: "once" | "always" | "reject") => {
    if (session)
      void answerApproval(connection, session.id, id, decision).catch(fail);
  };

  const running = RUNNING.has(view.state);
  const live = session && !["closed", "error"].includes(view.state);
  const labelOf = useCallback(
    (id: string) => harnesses.find((h) => h.harness === id)?.label ?? id,
    [harnesses],
  );
  const label = session ? labelOf(session.harness) : "";
  const current = harnesses.find((h) => h.harness === harness);
  /** No session yet, and one can be started here. */
  const ready = !session && !!current?.installed && !!project && !starting;

  function deliver(text: string) {
    if (!session) return;
    void sendMessage(connection, session.id, text).catch((e) => {
      setDraft(text);
      fail(e);
    });
  }
  // what waited goes when the turn ends
  useEffect(() => {
    if (running || !live) return;
    const head = extras.next();
    if (head) deliver(head.text);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, live, extras.queue]);

  const messages: AgentChatMessage[] = useMemo(
    () =>
      view.turns.flatMap((turn, i) => {
        const last = i === view.turns.length - 1;
        const tools = timelineEntries(turn, session?.project);
        return [
          ...(turn.user
            ? [
                {
                  id: `${turn.id}-u`,
                  role: "user" as const,
                  content: turn.user,
                },
              ]
            : []),
          {
            id: `${turn.id}-a`,
            role: "assistant" as const,
            name: label,
            status:
              last && running
                ? {
                    label: t(
                      view.state === "waiting_approval"
                        ? "agent.status.waiting"
                        : "agent.status.running",
                    ),
                    phase:
                      view.state === "waiting_approval"
                        ? ("waiting" as const)
                        : ("acting" as const),
                    active: view.state !== "waiting_approval",
                  }
                : undefined,
            content: turn.text,
            streaming: last && running,
            reasoning: turn.reasoning.trim()
              ? {
                  content: turn.reasoning,
                  streaming: last && running && !turn.text,
                  doneLabel: turn.text ? t("agent.thought") : undefined,
                  labels: { title: t("agent.thinking") },
                }
              : undefined,
            tools,
            actionBar:
              turn.text && !(last && running)
                ? {
                    copy: turn.text,
                    labels: {
                      copy: t("playground.reply.copy"),
                      copied: t("playground.reply.copied"),
                    },
                  }
                : undefined,
            toolsLabels: {
              summary: ({ tools: n }: { tools: number }) =>
                t("agent.toolCalls", { n }),
            },
            onApprove: (id: string) => answer(id, "once"),
            onApproveAlways: (id: string) => answer(id, "always"),
            onReject: (id: string) => answer(id, "reject"),
            renderContent: (
              text: string,
              { streaming }: { streaming: boolean },
            ) => (
              <Suspense
                fallback={
                  <div className="whitespace-pre-wrap text-sm leading-7">
                    {text}
                  </div>
                }
              >
                <Markdown content={text} streaming={streaming} />
              </Suspense>
            ),
            badges: turn.usage ? (
              <GenerationStats
                variant="inline"
                inputTokens={turn.usage.input}
                outputTokens={turn.usage.output}
                formatNumber={number}
                labels={{ in: t("agent.usage.in"), out: t("agent.usage.out") }}
              />
            ) : undefined,
            notice: turn.error
              ? {
                  reason: "failed" as const,
                  title: t("agent.failed"),
                  detail: turn.error,
                  // the same request again, while the session still takes one
                  onRetry:
                    last && live && !running && turn.user
                      ? () => deliver(turn.user)
                      : undefined,
                  labels: { retry: t("common.retry") },
                }
              : undefined,
          },
        ];
      }),
    // answer closes over the session id only
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [view, running, label, session?.id, session?.project],
  );

  const title = session
    ? session.project.split("/").pop() || session.project
    : t("agent.new");
  const barMenu = (
    <div className="flex items-center gap-2">
      {live && (
        <IconButton
          className="card bar-pill-icon inline-flex items-center justify-center rounded-full"
          label={t("agent.close")}
          icon={<X size={16} />}
          onClick={() => void end(session.id)}
        />
      )}
      <IconButton
        className="card bar-pill-icon inline-flex items-center justify-center rounded-full"
        label={t("agent.new")}
        icon={<SquarePen size={16} />}
        onClick={() => {
          setSession(null);
          setView(initialView());
        }}
      />
    </div>
  );

  // before a session: what to start and where, under the greeting
  const empty = (
    <div className="flex w-full flex-col items-center gap-4">
      <ChatEmptyState
        avatar={<BrandMark size={44} />}
        title={
          <span className="text-2xl tracking-tight">
            {t("agent.empty.title")}
          </span>
        }
        subtitle={t("agent.empty.body")}
      />
    </div>
  );

  const sessionList = {
    sessions,
    activeId: session?.id,
    running,
    labelOf,
    onOpen: (s: SessionSummary) => {
      setSession(s);
    },
    onClose: (id: string) => void end(id),
  };

  const notices = (
    <>
      {problem && (
        <Alert
          variant="error"
          className="mb-2"
          onDismiss={() => setProblem(null)}
          dismissLabel={t("shell.busy.dismiss")}
        >
          {problem}
        </Alert>
      )}
      {!live && current && !current.installed && (
        <Alert
          variant="neutral"
          className="mb-2"
          data-testid="agent-install"
          title={t("agent.installHint", { name: current.label })}
        >
          {current.install && (
            <CopyField
              label={t("agent.installCommand")}
              value={current.install}
              labels={copyLabels()}
            />
          )}
          {current.searched_path && (
            <Details label={t("agent.searchedPath")}>
              <p className="mt-1 break-all font-mono">
                {current.searched_path}
              </p>
            </Details>
          )}
        </Alert>
      )}
      {!live && !problem && projects.length === 0 && (
        <Alert
          variant="neutral"
          className="mb-2"
          title={t("agent.noRoots", { roots: configured.join(", ") })}
        />
      )}
    </>
  );

  return (
    <div
      className="flex min-h-0 flex-1 bg-background pt-(--bar-clear) text-left"
      data-testid="agent"
    >
      {chatSlot &&
        createPortal(
          <Suspense fallback={null}>
            <AgentSessions {...sessionList} />
          </Suspense>,
          chatSlot,
        )}
      {barTitle &&
        createPortal(
          <span
            className="truncate text-ui font-medium"
            title={session ? `${label} · ${session.project}` : undefined}
            data-testid="chat-title"
          >
            {title}
            {session && (
              <span className="ml-2 font-normal text-muted-foreground">
                {label}
              </span>
            )}
          </span>,
          barTitle,
        )}
      {barActions && createPortal(barMenu, barActions)}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <AgentChat
          data-testid="agent-chat"
          dockClassName="pb-[max(0.75rem,env(safe-area-inset-bottom),var(--island-clear,0px))]"
          assistantAvatar={<BrandMark size={20} />}
          jumpToLatestLabel={t("playground.jumpLatest")}
          empty={empty}
          list={{
            onQuote: live ? extras.onQuote : undefined,
            turnNavigation: true,
            labels: {
              ...chatListLabels(),
              quote: t("playground.message.quote"),
            },
          }}
          foldLabels={foldLabels()}
          messages={messages}
          notices={notices}
          footnote={
            <FolderLine
              choices={
                session
                  ? [
                      {
                        id: session.project,
                        name: title,
                        path: session.project,
                      },
                    ]
                  : projects.map((p) => ({
                      id: p.path,
                      name: p.name,
                      path: p.path,
                    }))
              }
              value={session?.project ?? project}
              locked={!!session}
              onChange={(id) => id && setProject(id)}
            />
          }
          composer={{
            value: draft,
            onChange: setDraft,
            onSend: () => {
              const text = extras.compose(draft);
              if (!text || !(live || ready)) return;
              setDraft("");
              extras.taken();
              if (!live) return void start(text);
              if (running) extras.wait(text, null);
              else deliver(text);
            },
            onStop: () => {
              const waiting = extras.drain().map((q) => q.text);
              if (waiting.length)
                setDraft((d) => [...waiting, d].filter(Boolean).join("\n\n"));
              if (session)
                void cancelSession(connection, session.id).catch(fail);
            },
            loading: running || starting,
            minRows: 1,
            toolbar: (
              <>
                {!session && (
                  <div
                    role="group"
                    aria-label={t("agent.harness")}
                    data-testid="agent-toolbar"
                    className="w-36"
                  >
                    <Picker
                      className="w-full"
                      size="sm"
                      aria-label={t("agent.harness")}
                      searchable={false}
                      value={harness}
                      onChange={setHarness}
                      options={harnesses.map((h) => ({
                        value: h.harness,
                        label: h.label,
                        meta: h.installed
                          ? (h.version ?? undefined)
                          : t("agent.notInstalled"),
                      }))}
                      labels={{ placeholder: t("agent.harness") }}
                    />
                  </div>
                )}
                <SegmentedTray
                  aria-label={t("work.mode.label")}
                  value="build"
                  onChange={(v) => v === "plan" && notYet()}
                  options={[
                    {
                      value: "build",
                      icon: Hammer,
                      label: t("work.mode.build"),
                    },
                    {
                      value: "plan",
                      icon: Compass,
                      label: t("work.mode.plan"),
                    },
                  ]}
                />
              </>
            ),
            // chosen before the session starts, at the end of the row as in the chat
            meter:
              !session && chatModels.length > 0 ? (
                <ModelPicker
                  variant="ghost"
                  size="sm"
                  align="end"
                  className="min-w-0"
                  label={t("agent.model")}
                  models={chatModels}
                  value={model}
                  onChange={setModel}
                />
              ) : undefined,
            tools: [
              {
                id: "keep",
                label: t("agent.keep"),
                description: t("agent.keepHelp"),
                icon: <InfinityIcon aria-hidden />,
                active: false,
                onToggle: notYet,
              },
            ],
            // the permission is chosen before the session starts; a running one keeps what it started with
            modes: session
              ? undefined
              : {
                  value: autoEdits ? "auto" : "ask",
                  label: t("agent.permission"),
                  onChange: (v: string) => setAutoEdits(v === "auto"),
                  options: [
                    {
                      value: "ask",
                      label: t("agent.askEdits"),
                      icon: <Hand />,
                    },
                    {
                      value: "auto",
                      label: t("agent.autoEdits"),
                      icon: <ShieldCheck />,
                      caution: true,
                    },
                  ],
                },
            // it cannot be typed in only where nothing can be started
            disabled: !live && !ready && !starting,
            keepPickers: true,
            sendDisabled: starting || (!draft.trim() && !extras.hasPastes),
            sendWhileLoading: true,
            allowSendEmpty: extras.hasPastes,
            queue: extras.queueProps,
            longPaste: extras.longPaste,
            quote: extras.quoteProps,
            placeholder: t(
              live || ready || starting
                ? "agent.placeholder"
                : "agent.placeholderIdle",
            ),
            labels: {
              ...composerLabels(),
              send: t("agent.send"),
              stop: t("agent.cancel"),
            },
          }}
        />
      </div>
    </div>
  );
}
