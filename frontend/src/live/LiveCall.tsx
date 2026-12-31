import {
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import {
  Alert,
  Button,
  Dialog,
  DialogContent,
  DialogTitle,
  useBodyScrollLock,
} from "@yuhuanowo/yunui";
import { AgentOrb, CallControls, LiveCallShell } from "@yuhuanowo/yunui/voice";
import { Maximize2, Mic } from "lucide-react";
import { ApiError, type Connection } from "../api";
import { t, useLocale } from "../i18n/index.ts";
import { useModelDirectory } from "../model-directory";
import { modelLabel, type Engine } from "../ui";
import { browserIO } from "./live-audio";
import {
  memoryInstructions,
  remember,
  searchNotes,
  takeNote,
  type Written,
} from "./live-memory";
import { answering, ownVoice } from "./live-models";
import { LiveSession, type LiveIO, type LiveTurn } from "./live-session";
import { liveConfig, prepareModels } from "./live-start";
import {
  Call,
  callLabels,
  Elapsed,
  ORB_SIZE,
  useCall,
  type OfferedPage,
} from "./LiveRoom";
import { LiveAsk, useLiveChoice } from "./LiveSetup";
import { registerCall } from "./call.ts";
import { isActive, type News, type Task } from "./task-bus";
import { spokenAsShown } from "../zh-tw.ts";
import { callsWith, taskBus } from "./task-shared";
import { newsText, taskTools } from "./task-tools";

export interface LiveResult {
  turns: LiveTurn[];
  /** The model that answered. */
  model: string;
}

/** Times a lost connection is taken up again before the person is asked. */
const RECONNECTS = 3;
const LOCK = "yunshu.live";

/**
 * One conversation at a time in a browser: the microphone and the one GPU are shared. Resolves with what lets it go,
 * or null when another tab has it.
 */
function holdTheCall(): Promise<(() => void) | null> {
  if (!navigator.locks) return Promise.resolve(() => {});
  return new Promise((resolve) => {
    void navigator.locks.request(LOCK, { ifAvailable: true }, (lock) => {
      if (!lock) return resolve(null);
      return new Promise<void>((release) => resolve(release));
    });
  });
}

/**
 * A live conversation. It shows the choice of models first unless `autoStart` finds nothing to ask about. It can be
 * made small and stay while other pages are used; closing it lets go of the microphone, the camera and the sound.
 */
export default function LiveCall({
  connection,
  engine,
  prefer,
  context,
  system,
  autoStart = false,
  active = true,
  onClose,
}: {
  connection: Connection;
  engine: Engine;
  /** The chat's model. */
  prefer?: string;
  /** Earlier messages the model should know. */
  context?: readonly { role: "user" | "assistant"; text: string }[];
  system?: string;
  /** "confirmed": the person has seen the choice, and what it unloads, where they pressed start. */
  autoStart?: boolean | "confirmed";
  /** False once the page it was started from is left: it hangs up unless it was made small. */
  active?: boolean;
  onClose: (result: LiveResult) => void;
}) {
  useLocale();
  // the names of the top line are read again when the engine's names arrive
  useModelDirectory();
  // the button that opened this: the focus goes back to it
  const [opener] = useState(() => document.activeElement as HTMLElement | null);
  const setup = useLiveChoice(engine, connection, prefer);
  const [session, setSession] = useState<LiveSession | null>(null);
  const [preparing, setPreparing] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const [small, setSmall] = useState(false);
  const [reconnecting, setReconnecting] = useState(false);
  const [offered, setOffered] = useState<OfferedPage | null>(null);
  const [written, setWritten] = useState<
    (Written & { kind: "note" | "memory" }) | null
  >(null);
  const current = useRef<LiveSession | null>(null);
  /** Turns of earlier sessions of this conversation (before a reconnect). */
  const before = useRef<LiveTurn[]>([]);
  const answered = useRef("");
  /** The models of this conversation, for its top line. */
  const [names, setNames] = useState<string[]>([]);
  const attempt = useRef(0);
  const tries = useRef(0);
  const release = useRef<(() => void) | null>(null);
  const bus = taskBus(connection);
  /** What was handed to the background in this conversation: kept across a reconnect. */
  const handed = useRef(
    new Map<string, { id: string; turns: number; kind: string }>(),
  );

  /** Times the person spoke in earlier sessions of this conversation. */
  const spoken = useRef(0);

  /** The words said so far, for a task to understand what is meant. */
  const dialogue = () =>
    [...before.current, ...(current.current?.getSnapshot().turns ?? [])]
      .filter((x) => x.text)
      .slice(-8)
      .map((x) => ({ role: x.role, text: x.text }));

  async function start() {
    const mine = ++attempt.current;
    const { choice, models } = setup;
    const earlier = current.current?.getSnapshot().turns ?? [];
    spoken.current += current.current?.spokenTimes() ?? 0;
    current.current?.end();
    current.current = null;
    setSession(null);
    before.current = [
      ...before.current,
      ...earlier.filter((x) => x.text || x.spoken),
    ];
    setFailed(null);
    setPreparing(true);
    // the speaker is made now, while the press still counts for the browser
    const speaker = browserIO.openSpeaker();
    const io: LiveIO = { ...browserIO, openSpeaker: () => speaker };
    try {
      const held = release.current ?? (await holdTheCall());
      // A hang-up can finish while the browser is still granting the lock.
      if (mine !== attempt.current) {
        held?.();
        return speaker.close();
      }
      release.current = held;
      if (!release.current) throw new Error(t("studio.live.elsewhere"));
      callsWith(choice);
      await prepareModels(connection, choice, models);
      if (mine !== attempt.current) return speaker.close();
      const tools = taskTools({
        bus,
        context: () => [...(context ?? []).slice(-6), ...dialogue()],
        look: () => current.current?.look() ?? false,
        offerPage: setOffered,
        handed: handed.current,
        turns: () => spoken.current + (current.current?.spokenTimes() ?? 0),
        notes: {
          take: (title, text) =>
            setWritten({ ...takeNote(title, text), kind: "note" }),
          find: searchNotes,
          ...(choice.memory
            ? {
                remember: (fact: string) =>
                  setWritten({ ...remember(fact), kind: "memory" }),
              }
            : {}),
        },
      });
      const running = bus
        .getSnapshot()
        .filter(isActive)
        .map((x) => `${x.id} "${x.title}"`);
      const config = liveConfig(connection, choice, models, {
        system: [
          system,
          choice.memory ? memoryInstructions() : "",
          running.length ? `Tasks still going: ${running.join(", ")}.` : "",
        ]
          .filter(Boolean)
          .join("\n\n"),
        tools,
        context: [
          ...(context ?? []),
          ...before.current
            .filter((x) => x.text)
            .map((x) => ({ role: x.role, text: x.text })),
        ],
      });
      answered.current = config.model;
      setNames(
        (ownVoice(models.find((m) => m.id === choice.main))
          ? [config.model]
          : [config.model, choice.tts]
        ).filter(Boolean),
      );
      const next = new LiveSession(config, io);
      current.current = next;
      setSession(next);
      setPreparing(false);
      void engine.refresh();
      await next.start();
    } catch (e) {
      speaker.close();
      if (mine !== attempt.current) return;
      setPreparing(false);
      setReconnecting(false);
      setFailed(
        (e instanceof ApiError
          ? e.publicMessage
          : e instanceof Error
            ? e.message
            : "") || t("studio.live.startFailed"),
      );
      void engine.refresh();
    }
  }
  const startRef = useRef(start);
  startRef.current = start;

  const started = useRef(false);
  useEffect(() => {
    if (!autoStart || started.current || !setup.ready) return;
    if (autoStart !== "confirmed" && setup.unload.length) return;
    started.current = true;
    void start();
    // once, when the engine's models are known
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoStart, setup.ready, setup.unload.length]);

  // what comes back from the tasks is said when nobody is talking; and a lost connection is taken up again
  useEffect(() => {
    if (!session) return;
    const deliver = (task: Task, news: News) => {
      session.tell(newsText(task, news), () => bus.told(task.id));
      if (news === "question") session.chime();
    };
    const stopNews = bus.onNews(deliver);
    for (const task of bus.getSnapshot())
      if (!task.told)
        deliver(
          task,
          task.state === "waiting"
            ? "question"
            : task.state === "done"
              ? "result"
              : "failed",
        );
    let timer: ReturnType<typeof setTimeout> | null = null;
    const watch = () => {
      const now = session.getSnapshot();
      if (now.startedAt !== null && !now.problem) {
        tries.current = 0;
        setReconnecting(false);
      }
      if (now.problem === "lost" && !timer) {
        if (tries.current >= RECONNECTS) return setReconnecting(false);
        setReconnecting(true);
        timer = setTimeout(
          () => void startRef.current(),
          1000 * 2 ** tries.current++,
        );
      }
    };
    const stopWatch = session.subscribe(watch);
    watch();
    return () => {
      stopNews();
      stopWatch();
      if (timer) clearTimeout(timer);
    };
  }, [session, bus]);

  /** End the session and hand over what was said, once. */
  const given = useRef(false);
  function finish() {
    attempt.current++;
    const live = current.current;
    const turns = [...before.current, ...(live?.getSnapshot().turns ?? [])]
      .filter((x) => x.text)
      .map((x) => ({ ...x, text: spokenAsShown(x.text) }));
    live?.end();
    current.current = null;
    before.current = [];
    release.current?.();
    release.current = null;
    return { turns, model: answered.current };
  }
  const close = () => {
    given.current = true;
    onClose(finish());
    void engine.refresh();
  };
  const leaving = useRef(() => {});
  leaving.current = () => {
    const result = finish();
    // the view was left with the conversation open: its words are kept all the same
    if (!given.current && result.turns.length) {
      given.current = true;
      onClose(result);
    }
  };
  useEffect(() => {
    // the tab is closed or the page left: nothing may stay open
    const leave = () => current.current?.end();
    window.addEventListener("pagehide", leave);
    return () => {
      window.removeEventListener("pagehide", leave);
      leaving.current();
      started.current = false;
    };
  }, []);
  // a second call button brings this one back to the front
  useEffect(() => registerCall(() => setSmall(false)), []);
  useEffect(() => {
    if (!active && !small) close();
    // only when the page is left: making it full size again elsewhere keeps the conversation
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active]);

  if (small && session)
    return createPortal(
      <Mini
        session={session}
        bus={bus}
        model={answered.current}
        onExpand={() => setSmall(false)}
        onHangUp={close}
      />,
      document.body,
    );
  // nothing to ask: the models are on their way, and the orb says so
  const coming =
    preparing ||
    (!!autoStart &&
      !failed &&
      !setup.missing.length &&
      !setup.gone.length &&
      !(autoStart !== "confirmed" && setup.ready && setup.unload.length));
  if (session || coming)
    return createPortal(
      <Screen
        opener={opener}
        onClose={close}
        onPointerDown={() => session?.resume()}
      >
        {session ? (
          <Call
            session={session}
            model={answered.current}
            names={names.map((id) => modelLabel(id))}
            bus={bus}
            offered={offered}
            written={written}
            onUndo={() => {
              written?.undo();
              setWritten(null);
            }}
            dialogue={dialogue}
            sees={setup.sees}
            earlier={before.current}
            reconnecting={reconnecting}
            onReconnect={() => {
              tries.current = 0;
              void start();
            }}
            onSmall={() => setSmall(true)}
            onHangUp={close}
          />
        ) : (
          <LiveCallShell
            label={t("studio.live.title")}
            orb={
              <AgentOrb
                state={reconnecting ? "offline" : "connecting"}
                seed={answering(setup.choice)}
                size={ORB_SIZE}
                label={t("studio.live.preparing")}
              />
            }
            status={
              <span data-testid="voice-state">
                {reconnecting
                  ? t("studio.live.reconnecting")
                  : t("studio.live.preparing")}
              </span>
            }
            controls={
              <CallControls size="lg" onHangUp={close} labels={callLabels()} />
            }
          />
        )}
      </Screen>,
      document.body,
    );
  return (
    <Dialog open onOpenChange={(open) => !open && close()}>
      <DialogContent
        aria-describedby={undefined}
        closeLabel={t("studio.live.close")}
        onInteractOutside={(e) => e.preventDefault()}
        onCloseAutoFocus={(e) => {
          e.preventDefault();
          opener?.focus();
        }}
        data-testid="live-call"
      >
        <DialogTitle>{t("studio.live.title")}</DialogTitle>
        <div className="space-y-4">
          {failed && <Alert variant="error">{failed}</Alert>}
          <LiveAsk setup={setup} />
          <Button
            className="w-full"
            disabled={!setup.ready || preparing}
            onClick={() => void start()}
            data-testid="voice-connect"
          >
            <Mic className="size-4" />
            {t("studio.live.start")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}

/**
 * The call over the whole window. No YunUI dialog is that large, and `LiveCallShell` covers a window without being
 * modal: the page behind is made inert, Escape hangs up unless a layer over the call took it, and the focus goes back.
 */
function Screen({
  opener,
  onClose,
  onPointerDown,
  children,
}: {
  opener: HTMLElement | null;
  onClose: () => void;
  onPointerDown: () => void;
  children: ReactNode;
}) {
  const box = useRef<HTMLDivElement>(null);
  const leave = useRef(onClose);
  leave.current = onClose;
  useBodyScrollLock(true);
  useEffect(() => {
    const page = document.getElementById("root");
    page?.setAttribute("inert", "");
    box.current?.focus();
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !e.defaultPrevented && !e.isComposing)
        leave.current();
    };
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("keydown", key);
      page?.removeAttribute("inert");
      opener?.focus();
    };
  }, [opener]);
  return (
    <div
      ref={box}
      role="dialog"
      aria-modal="true"
      aria-label={t("studio.live.title")}
      tabIndex={-1}
      onPointerDown={onPointerDown}
      className="bg-background fixed inset-0 z-50 flex h-dvh flex-col pt-[env(safe-area-inset-top)] pr-[env(safe-area-inset-right)] pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)] outline-none"
      data-testid="live-call"
    >
      {children}
    </div>
  );
}

/** The conversation made small: it goes on while other pages are used. */
function Mini({
  session,
  bus,
  model,
  onExpand,
  onHangUp,
}: {
  session: LiveSession;
  bus: ReturnType<typeof taskBus>;
  model: string;
  onExpand: () => void;
  onHangUp: () => void;
}) {
  const tasks = useSyncExternalStore(bus.subscribe, bus.getSnapshot);
  const { now, state, words, level, orb } = useCall(session, tasks);
  return (
    <div
      className="fixed top-[max(3.5rem,env(safe-area-inset-top))] right-3 z-50 max-w-[calc(100vw-1.5rem)]"
      data-testid="voice-mini"
    >
      <LiveCallShell
        variant="pill"
        label={t("studio.live.title")}
        orb={
          <AgentOrb
            ref={orb}
            state={state}
            level={level}
            seed={model}
            size={28}
            label={words}
          />
        }
        header={<span aria-live="polite">{words}</span>}
        status={
          now.startedAt !== null ? <Elapsed since={now.startedAt} /> : undefined
        }
        controls={
          <CallControls
            microphone={{
              on: !now.muted,
              onChange: (on) => session.setMuted(!on),
            }}
            extra={[
              {
                key: "expand",
                label: t("studio.live.expand"),
                icon: <Maximize2 />,
                onSelect: onExpand,
              },
            ]}
            onHangUp={onHangUp}
            labels={callLabels()}
          />
        }
      />
    </div>
  );
}
