import {
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Button, CustomSelect, IconButton } from "@yuhuanowo/yunui";
import { AgentChat, type AgentChatMessage } from "@yuhuanowo/yunui/ai";
import { ChatEmptyState, ChatHeader } from "@yuhuanowo/yunui/chat";
import { Hand, History, ShieldCheck, SquarePen, X } from "lucide-react";
import { BrandMark } from "./BrandMark";
import { lazyPart } from "./lazy-page";
import { Details } from "./Details";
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
import { useComposerExtras } from "./use-composer-extras.ts";
import { timelineEntries } from "./agent/timeline.ts";
import { initialView, reduce, type SessionView } from "./agent/view.ts";
import type { Connection } from "./api";

const Markdown = lazyPart(() => import("./chat/AnswerMarkdown"));
const AgentSessions = lazyPart(() => import("./AgentSessions"));
const AgentSessionsSheet = lazyPart(() =>
  import("./AgentSessions").then((m) => ({ default: m.AgentSessionsSheet })),
);

const RUNNING = new Set(["running", "waiting_approval"]);

/** The embedded coding agent: an open harness (opencode, pi, Codex, dsh) working in one project, in YunUI's AgentChat. */
export function Agent({ connection }: { connection: Connection }) {
  useLocale();
  const [harnesses, setHarnesses] = useState<Harness[]>([]);
  const [projects, setProjects] = useState<Project[]>([]);
  const [configured, setConfigured] = useState<string[]>([]);
  const [harness, setHarness] = useState("");
  const [project, setProject] = useState("");
  const [autoEdits, setAutoEdits] = useState(false);
  const [session, setSession] = useState<SessionSummary | null>(null);
  const [view, setView] = useState<SessionView>(initialView);
  const [draft, setDraft] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [sessionsOpen, setSessionsOpen] = useState(false);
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

  async function start() {
    setStarting(true);
    setProblem(null);
    try {
      const made = await createSession(connection, {
        harness,
        project,
        auto_approve_edits: autoEdits,
      });
      setSession(made);
      setSessions((all) => [made, ...all.filter((x) => x.id !== made.id)]);
    } catch (e) {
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
            footer: turn.error ? (
              <p className="text-xs text-error">{turn.error}</p>
            ) : undefined,
          },
        ];
      }),
    // answer closes over the session id only
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [view, running, label, session?.id, session?.project],
  );

  const header = (
    <ChatHeader
      left={
        <div className="flex min-w-0 items-center gap-2.5">
          <span className="shrink-0">
            <BrandMark size={16} />
          </span>
          <div className="min-w-0">
            <span className="block truncate text-sm font-medium">
              {session
                ? session.project.split("/").pop() || session.project
                : t("agent.new")}
            </span>
            {session && (
              <span
                className="block truncate text-xs text-muted-foreground max-sm:hidden"
                title={session.project}
              >
                {label} · {session.project}
              </span>
            )}
          </div>
        </div>
      }
      actions={
        <div className="flex items-center gap-1">
          <IconButton
            size="sm"
            className="lg:hidden"
            label={t("agent.sessions")}
            icon={<History size={16} />}
            onClick={() => setSessionsOpen(true)}
          />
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
      }
    />
  );

  // before a session: what to start and where, under the greeting
  const empty = (
    <div className="flex w-full flex-col items-center gap-4">
      <ChatEmptyState
        title={t("agent.empty.title")}
        subtitle={t("agent.empty.body")}
      />
      {!session && (
        <div
          className="flex w-full max-w-xl flex-wrap items-center justify-center gap-2 max-sm:flex-col max-sm:items-stretch"
          data-testid="agent-toolbar"
        >
          <div className="w-40 max-sm:w-full">
            <div role="group" aria-label={t("agent.harness")}>
              <CustomSelect
                className="w-full"
                value={harness}
                onChange={setHarness}
                options={harnesses.map((h) => ({
                  value: h.harness,
                  label: h.installed
                    ? `${h.label}${h.version ? ` ${h.version}` : ""}`
                    : `${h.label} · ${t("agent.notInstalled")}`,
                }))}
              />
            </div>
          </div>
          <div
            role="group"
            aria-label={t("agent.project")}
            className="w-56 max-w-full max-sm:w-full"
          >
            <CustomSelect
              className="w-full"
              value={project}
              onChange={setProject}
              options={projects.map((p) => ({
                value: p.path,
                label: p.name,
              }))}
            />
          </div>
          <Button
            disabled={starting || !current?.installed || !project}
            onClick={() => void start()}
          >
            {t("agent.start")}
          </Button>
        </div>
      )}
    </div>
  );

  const sessionList = {
    sessions,
    activeId: session?.id,
    running,
    labelOf,
    onOpen: (s: SessionSummary) => {
      setSessionsOpen(false);
      setSession(s);
    },
    onClose: (id: string) => void end(id),
  };

  const notices = (
    <>
      {problem && (
        <p role="alert" className="mb-2 text-xs text-error">
          {problem}
        </p>
      )}
      {!live && current && !current.installed && (
        <div
          className="mb-2 space-y-1 text-xs text-muted-foreground"
          data-testid="agent-install"
        >
          <p>
            {t("agent.installHint", {
              name: current.label,
              command: current.install ?? "",
            })}
          </p>
          {current.searched_path && (
            <Details label={t("agent.searchedPath")}>
              <p className="mt-1 break-all font-mono">
                {current.searched_path}
              </p>
            </Details>
          )}
        </div>
      )}
      {!live && projects.length === 0 && (
        <p className="mb-2 text-xs text-muted-foreground">
          {t("agent.noRoots", { roots: configured.join(", ") })}
        </p>
      )}
    </>
  );

  return (
    <div
      className="flex min-h-0 flex-1 bg-background pt-(--bar-clear) text-left"
      data-testid="agent"
    >
      <div className="w-60 shrink-0 bg-muted-soft p-2 pb-[var(--island-clear,0px)] max-lg:hidden">
        <Suspense fallback={null}>
          <AgentSessions {...sessionList} />
        </Suspense>
      </div>
      {sessionsOpen && (
        <Suspense fallback={null}>
          <AgentSessionsSheet
            open
            onDismiss={() => setSessionsOpen(false)}
            {...sessionList}
          />
        </Suspense>
      )}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <AgentChat
          data-testid="agent-chat"
          dockClassName="pb-[max(0.75rem,env(safe-area-inset-bottom),var(--island-clear,0px))]"
          header={header}
          assistantAvatar={<BrandMark size={20} />}
          jumpToLatestLabel={t("playground.jumpLatest")}
          empty={empty}
          list={{
            onQuote: live ? extras.onQuote : undefined,
            labels: { quote: t("playground.message.quote") },
          }}
          messages={messages}
          notices={notices}
          composer={{
            value: draft,
            onChange: setDraft,
            onSend: () => {
              const text = extras.compose(draft);
              if (!text || !live) return;
              setDraft("");
              extras.taken();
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
            loading: running,
            minRows: 1,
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
            // nothing is typed before the session; the permission is chosen first, so it stays usable
            disabled: !live,
            keepPickers: true,
            sendDisabled: !draft.trim() && !extras.hasPastes,
            sendWhileLoading: true,
            allowSendEmpty: extras.hasPastes,
            queue: extras.queueProps,
            longPaste: extras.longPaste,
            quote: extras.quoteProps,
            placeholder: t(
              live ? "agent.placeholder" : "agent.placeholderIdle",
            ),
            labels: { send: t("agent.send"), stop: t("agent.cancel") },
          }}
        />
      </div>
    </div>
  );
}
