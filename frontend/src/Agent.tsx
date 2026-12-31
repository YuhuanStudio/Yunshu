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
  Button,
  CopyField,
  IconButton,
  Picker,
  SegmentedTray,
} from "@yuhuanowo/yunui";
import { AgentChat, type AgentChatMessage } from "@yuhuanowo/yunui/ai";
import {
  ChatAttachment,
  ChatAttachmentList,
  ChatEmptyState,
  GenerationStats,
} from "@yuhuanowo/yunui/chat";
import {
  Hand,
  ShieldCheck,
  SquarePen,
  X,
  Compass,
  Hammer,
  Wrench,
} from "lucide-react";
import { BrandMark } from "./BrandMark";
import { byStanding, firstPick, standing } from "./agent/pick.ts";
import { localStore } from "./local-store.ts";
import { routeHref } from "./route.ts";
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
import { AnsweredWith } from "./chat/AnsweredWith";
import { FolderLine } from "./chat/FolderLine";
import { t, tr, useLocale } from "./i18n/index.ts";
import { fileTile, pictureTile } from "./file-tile.tsx";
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
import { dropSecret, mayApprove, secrets } from "./agent/secret.ts";
import { useEscStop } from "./use-esc-stop.ts";
import {
  MAX_ATTACHED,
  MAX_ATTACHED_BYTES,
  readAttached,
  type Attached,
} from "./agent/attach.ts";
import { agentSettings, chatPrefs, type AgentMode } from "./chat-prefs.ts";
import { useLocalStore } from "./local-store.ts";
import { useComposerExtras } from "./use-composer-extras.ts";
import { modelFor } from "./default-models.ts";
import { sayGone } from "./default-gone.ts";
import { startCall } from "./live/call.ts";
import { useModelCards } from "./model-takes.ts";
import { timelineEntries } from "./agent/timeline.ts";
import { initialView, reduce, type SessionView } from "./agent/view.ts";
import { ApiError, type Connection } from "./api";

const HarnessIcon = lazyPart(() => import("./HarnessIcon"));
const Markdown = lazyPart(() => import("./chat/AnswerMarkdown"));
const AgentSessions = lazyPart(() => import("./AgentSessions"));
const Media = lazyPart(() => import("./agent/Media"));
// only an agent without a plan mode needs the reason's tooltip
const Reasoned = lazyPart(() =>
  import("./Reasoned").then((m) => ({ default: m.Reasoned })),
);

/** A file of a message: a picture shows itself, any other its name. */
const tileOf = (
  f: { name: string; mime?: string; data?: string },
  note?: string,
) =>
  f.data && f.mime?.startsWith("image/")
    ? pictureTile(f.name, `data:${f.mime};base64,${f.data}`)
    : fileTile(f.name, { note });
const RUNNING = new Set(["running", "waiting_approval"]);

/** The sentence for the person, then on further lines what the server or the agent said, for ``details``. */
function failureText(e: unknown): string {
  if (!(e instanceof Error)) return String(e);
  const said = e instanceof ApiError ? e.detail : undefined;
  return typeof said === "string" && said !== e.message
    ? `${e.message}\n${said}`
    : e.message;
}

const NewFolder = lazyPart(() => import("./agent/NewFolder.tsx"));

const lastHarness = localStore<string>(
  "yunshu.agent.harness",
  "",
  (v): v is string => typeof v === "string",
);

/** The embedded coding agent: a harness (opencode, Codex, pi, or an ACP agent) working in one project, in YunUI's AgentChat. */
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
  const [naming, setNaming] = useState(false);
  const [harness, setHarness] = useState("");
  const [project, setProject] = useState("");
  const [autoEdits, setAutoEdits] = useState(false);
  const [picked, setModel] = useState("");
  const chatModels = models.filter((m) => supportsChat(m) && runsAlone(m));
  const cards = useModelCards(connection, models);
  // what is shown is what is sent; the default for the agent unless another was chosen
  const preset = modelFor(connection.baseUrl, "agent", models ?? [], cards);
  const model = picked || preset.model?.id || "";
  useEffect(() => {
    if (!picked && preset.gone) sayGone(preset.gone);
  }, [picked, preset.gone]);
  const [session, setSession] = useState<SessionSummary | null>(null);
  const [view, setView] = useState<SessionView>(initialView);
  const [draft, setDraft] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [files, setFiles] = useState<Attached[]>([]);
  // chosen before the session starts, like the permission
  const [engineTools, setEngineTools] = useState(false);
  const [starting, setStarting] = useState(false);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const lastSeq = useRef(0);
  // a session started elsewhere can be watched and stopped here, not approved
  const held = useLocalStore(secrets);
  const may = !session || mayApprove(session, held);
  // what waits belongs to the session it was written in, not to the one on screen when that turn ends
  const extras = useComposerExtras<string>(
    undefined,
    (of) => of === session?.id,
  );
  // Build or plan: what was picked here, else the session's, else the default for new ones.
  const [pickedMode, setPickedMode] = useState<AgentMode | null>(null);
  const prefs = useLocalStore(chatPrefs);
  const planner = harnesses.find(
    (h) => h.harness === (session?.harness ?? harness),
  );
  const canPlan = !!planner?.modes?.includes("plan");
  const mode: AgentMode = !canPlan
    ? "build"
    : (pickedMode ??
      (session ? (view.mode ?? session.mode ?? "build") : prefs.agentMode));
  // read where a message leaves, so a retry kept from an earlier render cannot send an old mode
  const sendMode = useRef<AgentMode | undefined>(undefined);
  sendMode.current = canPlan ? mode : undefined;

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
        // ready ones first; the rest show what to install when picked
        const sorted = byStanding(h.data);
        setHarnesses(sorted);
        setProjects(p.projects);
        setConfigured(p.configured);
        setHarness((cur) => cur || firstPick(sorted, lastHarness.get()));
        setProject(
          (cur) => cur || (p.projects[1] ?? p.projects[0])?.path || "",
        );
        setSessions(s.data.filter((x) => x.state !== "closed"));
        const live = s.data.find((x) => x.state !== "closed");
        if (live) setSession((cur) => cur ?? live);
      } catch (e) {
        if (!ctl.signal.aborted) setProblem(failureText(e));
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
    setPickedMode(null);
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
        } catch (e) {
          if (ctl.signal.aborted) return;
          // the console no longer knows the session (it was restarted): asking again cannot help
          if (e instanceof ApiError && e.status === 404) {
            dropSecret(sid);
            setSessions((all) => all.filter((x) => x.id !== sid));
            setView((v) => ({ ...v, state: "closed" }));
            setProblem(t("agent.gone"));
            return;
          }
        }
        await new Promise((r) => setTimeout(r, 1000));
      }
    })();
    return () => ctl.abort();
  }, [connection, sid]);

  const fail = useCallback((e: unknown) => setProblem(failureText(e)), []);

  const startStop = useRef<AbortController | null>(null);
  /** The first message starts the session: there is nothing to press before typing. */
  async function start(text: string) {
    const stop = new AbortController();
    startStop.current = stop;
    setStarting(true);
    setProblem(null);
    try {
      const offers = !!current?.honours?.includes("engine_tools");
      const made = await createSession(connection, {
        engine_tools: offers && engineTools,
        harness,
        project,
        model: model || undefined,
        auto_approve_edits: autoEdits,
        mode: sendMode.current,
        ...agentSettings(prefs),
      });
      // stopped before there was a session: nothing was asked of the agent
      if (stop.signal.aborted) {
        dropSecret(made.id);
        setDraft(text);
        await closeSession(connection, made.id);
        return;
      }
      setSession(made);
      setSessions((all) => [made, ...all.filter((x) => x.id !== made.id)]);
      await sendMessage(connection, made.id, text, sendMode.current, files);
      setFiles([]);
      // stopped while the message was on its way: a stop sent before it had nothing to stop
      if (stop.signal.aborted) await cancelSession(connection, made.id);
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
    dropSecret(id);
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
  // a setting that was asked for and this agent cannot do is said, not dropped in silence
  const wanted = agentSettings(prefs);
  const ignored = current
    ? [
        wanted.sandbox && !current.honours?.includes("sandbox") && "sandbox",
        !wanted.subagents &&
          !current.honours?.includes("subagents") &&
          "subagents",
      ].filter((x): x is string => !!x)
    : [];
  /** No session yet, and one can be started here. */
  const ready = !session && !!current?.installed && !!project && !starting;

  function deliver(text: string) {
    if (!session) return;
    const asked = sendMode.current;
    const sent = files;
    setFiles([]);
    void sendMessage(connection, session.id, text, asked, sent).catch((e) => {
      setFiles(sent);
      setDraft(text);
      fail(e);
    });
  }
  // told when the page is not on screen: a turn has ended, or something waits for an answer
  const was = useRef(view.state);
  useEffect(() => {
    const before = was.current;
    was.current = view.state;
    if (before === view.state || !RUNNING.has(before)) return;
    const kind =
      view.state === "waiting_approval"
        ? "approval"
        : view.state === "idle"
          ? "reply"
          : null;
    if (kind)
      void import("./system-notify.ts").then((m) => m.systemNotify(kind));
  }, [view.state]);
  // what waited goes when the turn ends
  const waits = extras.queue.length;
  const deliverNow = useRef(deliver);
  deliverNow.current = deliver;
  useEffect(() => {
    if (view.state !== "idle" || !waits) return;
    // a session just opened tells its story from the start: it is idle when nothing more comes
    const timer = setTimeout(() => {
      const head = extras.next();
      if (head) deliverNow.current(head.text);
    }, 250);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sid, view.state, view.lastSeq, waits]);

  // the stop button and Esc
  const halt = () => {
    const waiting = extras.drain().map((q) => q.text);
    if (waiting.length)
      setDraft((d) => [...waiting, d].filter(Boolean).join("\n\n"));
    if (starting) startStop.current?.abort();
    if (session) void cancelSession(connection, session.id).catch(fail);
  };
  useEscStop(() => running || starting, halt);

  async function attach(picked: File[]) {
    const room = MAX_ATTACHED - files.length;
    const fit = picked.filter((f) => f.size <= MAX_ATTACHED_BYTES);
    if (fit.length < picked.length || fit.length > room)
      setProblem(t("agent.attach.limit"));
    const read = await Promise.all(fit.slice(0, room).map(readAttached));
    setFiles((now) => [...now, ...read].slice(0, MAX_ATTACHED));
  }

  const messages: AgentChatMessage[] = useMemo(
    () =>
      view.turns.flatMap((turn, i) => {
        const last = i === view.turns.length - 1;
        const media = [
          ...turn.media,
          ...turn.tools.flatMap((x) => x.media ?? []),
        ];
        // a picture that comes with a request is shown inside its approval
        const asked = new Map(
          turn.approvals.flatMap((a) =>
            a.media?.length
              ? [
                  [
                    a.id,
                    <Suspense key={a.id} fallback={null}>
                      <Media items={a.media} />
                    </Suspense>,
                  ] as const,
                ]
              : [],
          ),
        );
        const tools = timelineEntries(turn, session?.project, asked, !may);
        return [
          ...(turn.user
            ? [
                {
                  id: `${turn.id}-u`,
                  role: "user" as const,
                  content: turn.user,
                  attachments: turn.attached?.length ? (
                    <ChatAttachmentList label={t("agent.media.files")}>
                      {turn.attached.map((f, n) => (
                        <ChatAttachment
                          key={n}
                          name={f.name}
                          {...tileOf(
                            f,
                            f.sent === "link"
                              ? t("agent.attach.linked")
                              : undefined,
                          )}
                        />
                      ))}
                    </ChatAttachmentList>
                  ) : undefined,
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
            attachments:
              media.length > 0 ? (
                <Suspense fallback={null}>
                  <Media items={media} />
                </Suspense>
              ) : undefined,
            streaming: last && running,
            reasoning: turn.reasoning.trim()
              ? {
                  content: turn.reasoning,
                  streaming: last && running && !!turn.thinking,
                  doneLabel: turn.thinking ? undefined : t("agent.thought"),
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
              completed: t("agent.tool.completed"),
              failed: t("agent.tool.failed"),
              running: t("agent.status.running"),
              waiting: t("agent.status.waiting"),
              cancelled: t("agent.tool.cancelled"),
              approved: t("agent.approval.allowed"),
              rejected: t("agent.approval.denied"),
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
            badges: (
              <>
                {session && <AnsweredWith model={session.model} />}
                {turn.usage && (
                  <GenerationStats
                    variant="inline"
                    inputTokens={turn.usage.input}
                    outputTokens={turn.usage.output}
                    formatNumber={number}
                    labels={{
                      in: t("agent.usage.in"),
                      out: t("agent.usage.out"),
                    }}
                  />
                )}
              </>
            ),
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
    [view, running, label, may, session?.id, session?.project],
  );

  const title = session
    ? session.project.split("/").pop() || session.project
    : t("agent.new");
  const barMenu = (
    <div className="flex items-center gap-2">
      {live && (
        <IconButton
          size="sm"
          label={t("agent.close")}
          icon={<X size={16} />}
          onClick={() => void end(session.id)}
        />
      )}
      <IconButton
        size="sm"
        label={t("agent.new")}
        icon={<SquarePen size={16} />}
        onClick={() => {
          setSession(null);
          setView(initialView());
        }}
      />
    </div>
  );

  const modeTray = (
    <fieldset
      data-testid="agent-mode"
      className="m-0 min-w-0 border-0 p-0 disabled:pointer-events-none disabled:opacity-50"
      disabled={!canPlan}
    >
      <SegmentedTray
        aria-label={t("work.mode.label")}
        value={mode}
        onChange={setPickedMode}
        options={[
          {
            value: "build" as const,
            icon: Hammer,
            label: t("work.mode.build"),
          },
          {
            value: "plan" as const,
            icon: Compass,
            label: t("work.mode.plan"),
          },
        ]}
      />
    </fieldset>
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
        labels={{ suggestions: t("common.suggestions") }}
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
          detailsLabels={{
            details: t("agent.details"),
            ...copyLabels(),
          }}
          // the sentence first; what the agent printed is folded under it
          details={problem.split("\n").slice(1).join("\n") || undefined}
        >
          {problem.split("\n")[0]}
        </Alert>
      )}
      {live && !may && (
        <Alert
          variant="neutral"
          className="mb-2"
          data-testid="agent-watching"
          title={t("agent.watching")}
        >
          <Button
            size="sm"
            variant="outline"
            onClick={() => void end(session.id)}
          >
            {t("agent.endAndRestart")}
          </Button>
        </Alert>
      )}
      {!live && current?.installed && ignored.length > 0 && (
        <Alert
          variant="neutral"
          className="mb-2"
          data-testid="agent-ignored"
          title={t("agent.ignored", {
            name: current.label,
            // i18n-keys: work.general.
            what: ignored.map((id) => tr(`work.general.${id}`)).join(", "),
          })}
        />
      )}
      {!live && current?.installed && current.unchecked && (
        <Alert
          variant="neutral"
          className="mb-2"
          data-testid="agent-unchecked"
          title={t("agent.unchecked", {
            name: current.label,
            version: current.version ?? "",
          })}
        />
      )}
      {!live && current && !current.installed && (
        <Alert
          variant="neutral"
          className="mb-2"
          data-testid="agent-install"
          title={
            current.needs
              ? t("agent.adapterHint", {
                  name: current.label,
                  adapter: current.needs,
                })
              : t("agent.installHint", { name: current.label })
          }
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
        >
          <a
            className="underline underline-offset-2"
            href={routeHref("settings", { q: "YUNSHU_AGENT_ROOTS" }, "config")}
          >
            {t("agent.noRootsOpen")}
          </a>
        </Alert>
      )}
    </>
  );

  return (
    <div
      className="flex min-h-0 flex-1 bg-background text-left"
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
              onNew={() => setNaming(true)}
              newLabel={t("agent.folder.new")}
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
              // files wait in the composer until the message that carries them leaves
              if (!live) return void start(text);
              if (running) extras.wait(text, session!.id);
              else deliver(text);
            },
            onStop: halt,
            loading: running || starting,
            minRows: 1,
            onCall: () =>
              startCall({
                page: "agent",
                prefer: model,
                onClose: ({ turns, model: by }) =>
                  void import("./live/keep-call").then((m) =>
                    m.keepCall(connection.baseUrl, by, turns),
                  ),
              }),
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
                      onChange={(id: string) => {
                        setHarness(id);
                        lastHarness.set(id);
                      }}
                      options={harnesses.map((h) => ({
                        value: h.harness,
                        label: h.label,
                        icon: (
                          <Suspense fallback={null}>
                            <HarnessIcon id={h.harness} />
                          </Suspense>
                        ),
                        // i18n-keys: agent.standing.
                        group: standing(h),
                        groupLabel: tr(`agent.standing.${standing(h)}`),
                        meta: h.version ?? undefined,
                      }))}
                      labels={{ placeholder: t("agent.harness") }}
                    />
                  </div>
                )}
                {planner && !canPlan ? (
                  <Suspense fallback={modeTray}>
                    <Reasoned reason={t("agent.noPlan")}>{modeTray}</Reasoned>
                  </Suspense>
                ) : (
                  modeTray
                )}
              </>
            ),
            // chosen before the session starts, at the end of the row as in the chat
            meter:
              !session && chatModels.length > 0 ? (
                <ModelPicker
                  variant="ghost"
                  size="sm"
                  align="end"
                  label={t("agent.model")}
                  models={chatModels}
                  value={model}
                  onChange={setModel}
                />
              ) : undefined,
            attach: true,
            onFiles: (picked: File[]) => void attach(picked).catch(fail),
            attachments: files.length ? (
              <ChatAttachmentList
                label={t("agent.media.files")}
                data-testid="agent-files"
              >
                {files.map((f, n) => (
                  <ChatAttachment
                    key={n}
                    name={f.name}
                    {...tileOf(f)}
                    actions={
                      <IconButton
                        size="sm"
                        label={t("agent.attach.remove", { name: f.name })}
                        icon={<X size={12} />}
                        onClick={() =>
                          setFiles((now) => now.filter((_, i) => i !== n))
                        }
                      />
                    }
                  />
                ))}
              </ChatAttachmentList>
            ) : undefined,
            tools: [
              ...(!session && current?.honours?.includes("engine_tools")
                ? [
                    {
                      id: "engine-tools",
                      label: t("agent.engineTools"),
                      description: t("agent.engineToolsHelp"),
                      icon: <Wrench aria-hidden />,
                      active: engineTools,
                      onToggle: () => setEngineTools((on) => !on),
                    },
                  ]
                : []),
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
              call: t("playground.composer.live"),
            },
          }}
        />
      </div>
      {naming && (
        <Suspense fallback={null}>
          <NewFolder
            connection={connection}
            onClose={() => setNaming(false)}
            onMade={(made) => {
              setProjects((now) => [...now, made]);
              setProject(made.path);
              setNaming(false);
            }}
          />
        </Suspense>
      )}
    </div>
  );
}
