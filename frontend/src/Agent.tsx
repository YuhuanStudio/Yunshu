import { useMinWidth } from "./ui";
import {
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Button, CustomSelect, Switch, Field } from "@yuhuanowo/yunui";
import { AgentChat, type AgentChatMessage } from "@yuhuanowo/yunui/ai";
import { ChatHeader } from "@yuhuanowo/yunui/chat";
import { Bot } from "lucide-react";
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
import { timelineEntries } from "./agent/timeline.ts";
import { initialView, reduce, type SessionView } from "./agent/view.ts";
import type { Connection } from "./api";

const Markdown = lazyPart(() => import("./chat/AnswerMarkdown"));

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
  const lastSeq = useRef(0);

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
      setSession(
        await createSession(connection, {
          harness,
          project,
          auto_approve_edits: autoEdits,
        }),
      );
    } catch (e) {
      fail(e);
    } finally {
      setStarting(false);
    }
  }
  async function end() {
    if (!session) return;
    try {
      await closeSession(connection, session.id);
    } catch (e) {
      fail(e);
    }
    setSession(null);
    setView(initialView());
  }
  const answer = (id: string, decision: "once" | "always" | "reject") => {
    if (session)
      void answerApproval(connection, session.id, id, decision).catch(fail);
  };

  const running = RUNNING.has(view.state);
  const live = session && !["closed", "error"].includes(view.state);
  const label =
    harnesses.find((h) => h.harness === session?.harness)?.label ??
    session?.harness ??
    "";
  const current = harnesses.find((h) => h.harness === harness);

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

  const phone = !useMinWidth(640);
  const startButton = (
    <Button
      size="sm"
      disabled={starting || !current?.installed || !project}
      onClick={() => void start()}
    >
      {t("agent.start")}
    </Button>
  );
  const header = (
    <ChatHeader
      // YunUI keeps its empty status and action slots in the row: on a phone their gaps would hold the toolbar 24 px short
      className="max-sm:gap-x-0 sm:h-auto sm:min-h-[62px] sm:flex-wrap sm:py-2.5"
      left={
        <div
          className="flex min-w-0 flex-1 flex-wrap items-center gap-x-3 gap-y-2 max-sm:flex-col max-sm:items-stretch"
          data-testid="agent-toolbar"
        >
          {live ? (
            <>
              <span className="text-sm font-medium">{label}</span>
              <span
                className="min-w-0 truncate text-xs text-muted-foreground"
                title={session.project}
              >
                {session.project}
              </span>
            </>
          ) : (
            <>
              <div
                role="group"
                aria-label={t("agent.harness")}
                className="w-40 max-sm:w-full"
              >
                <CustomSelect
                  className="w-full [&>div>button]:h-8 [&>div>button]:text-xs"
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
              <div
                role="group"
                aria-label={t("agent.project")}
                className="w-56 max-w-full max-sm:w-full"
              >
                <CustomSelect
                  className="w-full [&>div>button]:h-8 [&>div>button]:text-xs"
                  value={project}
                  onChange={setProject}
                  options={projects.map((p) => ({
                    value: p.path,
                    label: p.name,
                  }))}
                />
              </div>
              {/* a phone: the switch and the start button share the last row, under the two selects */}
              <div className="contents max-sm:flex max-sm:items-center max-sm:justify-between max-sm:gap-3">
                <Field
                  layout="check"
                  label={t("agent.autoEdits")}
                  className="w-auto"
                >
                  <Switch checked={autoEdits} onCheckedChange={setAutoEdits} />
                </Field>
                {phone && startButton}
              </div>
            </>
          )}
        </div>
      }
      actions={
        live ? (
          <Button size="sm" variant="outline" onClick={() => void end()}>
            {t("agent.close")}
          </Button>
        ) : (
          !phone && startButton
        )
      }
    />
  );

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
      className="flex min-h-0 flex-1 flex-col pt-(--bar-clear)"
      data-testid="agent"
    >
      <AgentChat
        data-testid="agent-chat"
        dockClassName="pb-[max(0.75rem,env(safe-area-inset-bottom),var(--island-clear,0px))] md:px-[calc(1.5rem+var(--yunui-scrollbar,0px))]"
        header={header}
        assistantAvatar={<BrandMark size={20} />}
        jumpToLatestLabel={t("playground.jumpLatest")}
        empty={{
          icon: <Bot size={22} />,
          title: t("agent.empty.title"),
          description: t("agent.empty.body"),
        }}
        messages={messages}
        notices={notices}
        composer={{
          value: draft,
          onChange: setDraft,
          onSend: () => {
            const text = draft.trim();
            if (!text || !live || running) return;
            setDraft("");
            void sendMessage(connection, session.id, text).catch((e) => {
              setDraft(text);
              fail(e);
            });
          },
          onStop: () => {
            if (session) void cancelSession(connection, session.id).catch(fail);
          },
          loading: running,
          disabled: !live,
          sendDisabled: !live || running || !draft.trim(),
          placeholder: t(live ? "agent.placeholder" : "agent.placeholderIdle"),
          labels: { send: t("agent.send"), stop: t("agent.cancel") },
        }}
      />
    </div>
  );
}
