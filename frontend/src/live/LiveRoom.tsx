import {
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type KeyboardEvent,
} from "react";
import {
  Alert,
  Badge,
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  IconButton,
  Sheet,
  StatusIndicator,
} from "@yuhuanowo/yunui";
import { ChatMessage } from "@yuhuanowo/yunui/chat";
import {
  AgentOrb,
  CallControls,
  CameraPreview,
  LiveCallShell,
  LiveCaptions,
  type AgentOrbHandle,
  type OrbState,
} from "@yuhuanowo/yunui/voice";
import {
  ExternalLink,
  Keyboard,
  ListPlus,
  ListTodo,
  Mic,
  Minimize2,
  MoreHorizontal,
  ScrollText,
} from "lucide-react";
import { t } from "../i18n/index.ts";
import { modelLabel, useMinWidth } from "../ui";
import { BrandMark } from "../BrandMark";
import { clock } from "../studio/studio-lib";
import { screenShareAvailable } from "./live-audio";
import { openSecure, useHttpsPort } from "../move-origin.ts";
import type { Written } from "./live-memory";
import { chatPrefs } from "../chat-prefs.ts";
import { useLocalStore } from "../local-store.ts";
import { speechInTaiwan, useTaiwan } from "../zh-tw.ts";
import { captionTail, orbStateOf } from "./live-orb";
import type { LiveSession, LiveTurn } from "./live-session";
import { HandOver, LiveTasks } from "./LiveTasks";
import { join, NOTHING, readFiles, TypeBar, type Attached } from "./LiveType";
import type { Task, TaskBus } from "./task-bus";
import type { PAGES_TO_OPEN } from "./task-tools";

export type OfferedPage = (typeof PAGES_TO_OPEN)[number];

/** The orb beside its words: as YunUI's own page sizes it. */
export const ORB_SIZE = "min(16rem, 58cqw, 40cqh)";

export function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <span
      className="shrink-0 tabular-nums"
      aria-label={t("studio.live.elapsed")}
      role="timer"
      data-testid="voice-time"
    >
      {clock(Math.floor(Math.max(0, now - since) / 1000))}
    </span>
  );
}

/** The words for a state of the orb. */
export const orbWords = (): Record<OrbState, string> => ({
  connecting: t("studio.live.state.connecting"),
  idle: t("studio.live.state.idle"),
  listening: t("studio.live.state.listening"),
  hearing: t("studio.live.state.hearing"),
  thinking: t("studio.live.state.thinking"),
  searching: t("studio.live.state.background"),
  working: t("studio.live.state.background"),
  speaking: t("studio.live.state.speaking"),
  asking: t("studio.live.task.state.waiting"),
  muted: t("studio.live.state.muted"),
  offline: t("studio.live.reconnecting"),
  error: t("studio.live.state.error"),
  ended: t("studio.live.state.ended"),
});

/** The orb of a session, with its words: each voice has its own level, and what happens once is played over it. */
export function useCall(
  session: LiveSession,
  tasks: readonly Task[],
  reconnecting = false,
) {
  const now = useSyncExternalStore(session.subscribe, session.getSnapshot);
  const state = orbStateOf(now, tasks, reconnecting);
  const words =
    state === "listening" && now.hold
      ? t("studio.live.state.hold")
      : // a call of the model's own, which is over in a moment
        state === "working" && now.activity === "tool"
        ? t("studio.live.state.working")
        : orbWords()[state];
  const level = useMemo(
    () => ({ hearing: session.micLevel, speaking: session.voiceLevel }),
    [session],
  );
  const orb = useRef<AgentOrbHandle>(null);
  const cuts = now.turns.filter((x) => x.cut).length;
  const done = tasks.filter((x) => x.state === "done").length;
  const failed = tasks.filter((x) => x.state === "failed").length;
  const was = useRef({ hearing: false, playing: false, cuts, done, failed });
  useEffect(() => {
    const before = was.current;
    const moment =
      cuts > before.cuts
        ? "interrupted"
        : done > before.done
          ? "done"
          : failed > before.failed
            ? "refused"
            : before.hearing && !now.hearing
              ? "noticed"
              : before.playing && !now.playing
                ? "arrived"
                : null;
    was.current = {
      hearing: now.hearing,
      playing: now.playing,
      cuts,
      done,
      failed,
    };
    if (moment) orb.current?.moment(moment);
  }, [now.hearing, now.playing, cuts, done, failed]);
  return { now, state, words, level, orb };
}

/** What was said, in the page's script. */
function Spoken({ text }: { text: string }) {
  const on = !!useLocalStore(chatPrefs).taiwan || speechInTaiwan();
  return useTaiwan(text, on) || t("studio.live.spoken");
}

/** Everything that was said, by who said it. */
function Transcript({
  turns,
  model,
}: {
  turns: readonly LiveTurn[];
  model: string;
}) {
  return (
    <div className="flex flex-col gap-2" data-testid="voice-transcript">
      {turns.map((x, i) => (
        <ChatMessage
          key={`${x.id}:${i}`}
          role={x.role}
          name={x.role === "user" ? t("studio.live.you") : modelLabel(model)}
          avatar={x.role === "user" ? undefined : <BrandMark size={20} />}
          badges={x.cut ? <Badge>{t("studio.live.interrupted")}</Badge> : null}
        >
          <Spoken text={x.text} />
        </ChatMessage>
      ))}
    </div>
  );
}

/** The conversation as it goes, in YunUI's live call: the orb, what is said, what is shared, the tasks, the buttons. */
export function Call({
  session,
  bus,
  offered,
  written,
  onUndo,
  dialogue,
  model,
  names,
  sees,
  earlier,
  reconnecting,
  onReconnect,
  onSmall,
  onHangUp,
}: {
  session: LiveSession;
  bus: TaskBus;
  offered: OfferedPage | null;
  written: (Written & { kind: "note" | "memory" }) | null;
  onUndo: () => void;
  dialogue: () => { role: "user" | "assistant"; text: string }[];
  model: string;
  names: readonly string[];
  sees: boolean;
  earlier: LiveTurn[];
  reconnecting: boolean;
  onReconnect: () => void;
  onSmall: () => void;
  onHangUp: () => void;
}) {
  const tasks = useSyncExternalStore(bus.subscribe, bus.getSnapshot);
  const { now, state, words, level, orb } = useCall(
    session,
    tasks,
    reconnecting,
  );
  const phone = !useMinWidth(640);
  const beside = useMinWidth(1024);
  const [captions, setCaptions] = useState(true);
  const [transcript, setTranscript] = useState(false);
  const [sheet, setSheet] = useState(false);
  const [bar, setBar] = useState<"type" | "hand" | null>(null);
  const [attached, setAttached] = useState<Attached>(NOTHING);
  const [refused, setRefused] = useState(false);
  // an item that opens a sheet or a field keeps the focus there, not back on the menu's button
  const picked = useRef(false);
  const turns = [...earlier, ...now.turns].filter((x) => x.text || x.spoken);
  // the two lines under the orb, in Taiwan's words when that is chosen
  const taiwan = !!useLocalStore(chatPrefs).taiwan || speechInTaiwan();
  const last = useTaiwan(turns.at(-1)?.text ?? "", taiwan);
  const prior = useTaiwan(turns.at(-2)?.text ?? "", taiwan);
  const stopped = now.state === "error";
  // opened over plain HTTP from another device: the same console answers in HTTPS, where the browser gives the microphone
  const insecure = now.problem === "insecure";
  const port = useHttpsPort(insecure);
  const secure = insecure ? port : null;
  const picture = stopped ? null : now.picture;
  const waiting = tasks.filter((x) => x.state === "waiting");

  async function add(files: File[]) {
    const { read, refused: left } = await readFiles(files, sees);
    setAttached((was) => join(was, read));
    setRefused(left > 0);
    setBar("type");
  }

  const talk = {
    onKeyDown: (e: KeyboardEvent) => {
      if (e.key !== " " && e.key !== "Enter") return;
      e.preventDefault();
      if (!e.repeat) session.press();
    },
    onKeyUp: (e: KeyboardEvent) => {
      if (e.key === " " || e.key === "Enter") session.releaseTalk();
    },
  };

  const toggle = (next: "type" | "hand") => setBar(bar === next ? null : next);
  const cannotSee = sees ? undefined : t("studio.live.cannotSee");
  const typeLabel = t("studio.live.type.open");
  const handLabel = t("studio.live.task.handOver");

  const header = (
    <>
      <h2 className="sr-only">{t("studio.live.title")}</h2>
      <span className="min-w-0 truncate" data-testid="voice-models">
        {names.join(" · ")}
      </span>
      {now.startedAt !== null && !stopped && <Elapsed since={now.startedAt} />}
      {!beside && tasks.length > 0 && (
        <Button
          size="sm"
          variant={waiting.length ? undefined : "outline"}
          onClick={() => setSheet(true)}
          data-testid="voice-tasks-pill"
        >
          <ListTodo className="size-4" />
          {t("studio.live.task.count", { n: tasks.length })}
        </Button>
      )}
      {!phone ? (
        <>
          <IconButton
            size="sm"
            label={t("studio.live.transcript.open")}
            icon={<ScrollText />}
            pressed={transcript}
            onClick={() => setTranscript(true)}
            data-testid="voice-transcript-open"
          />
          {!stopped && (
            <IconButton
              size="sm"
              label={t("studio.live.minimize")}
              icon={<Minimize2 />}
              onClick={onSmall}
              data-testid="voice-minimize"
            />
          )}
        </>
      ) : (
        !stopped && (
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <IconButton
                size="sm"
                label={t("studio.live.more")}
                icon={<MoreHorizontal />}
                data-testid="voice-more"
              />
            </DropdownMenuTrigger>
            <DropdownMenuContent
              align="end"
              onCloseAutoFocus={(e) => {
                if (picked.current) e.preventDefault();
                picked.current = false;
              }}
              onClickCapture={() => (picked.current = true)}
              onKeyDownCapture={(e) => {
                if (e.key === "Enter" || e.key === " ") picked.current = true;
              }}
            >
              <DropdownMenuItem onSelect={() => toggle("type")}>
                <Keyboard />
                {typeLabel}
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => toggle("hand")}>
                <ListPlus />
                {handLabel}
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => setTranscript(true)}>
                <ScrollText />
                {t("studio.live.transcript.open")}
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={onSmall}>
                <Minimize2 />
                {t("studio.live.minimize")}
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        )
      )}
    </>
  );

  const shown = picture && (
    <div className="flex size-full min-h-0 flex-col items-center gap-2">
      {picture === "screen" && (
        <div
          className="flex shrink-0 items-center gap-2 text-sm font-medium"
          data-testid="voice-sharing"
        >
          <StatusIndicator status="busy" pulse />
          {t("studio.live.screen.sharing")}
        </div>
      )}
      <CameraPreview
        stream={session.stream as MediaStream | null}
        mirrored={picture === "camera"}
        fit={picture === "screen" ? "contain" : "cover"}
        label={
          picture === "camera"
            ? t("studio.live.camera.label")
            : t("studio.live.screen.sharing")
        }
        labels={{ opening: t("studio.live.picture.opening") }}
        className="min-h-0 flex-1"
      />
      {now.seen && (
        <div
          className="text-muted-foreground flex shrink-0 items-center gap-2 text-xs"
          data-testid="voice-seen"
        >
          <img src={now.seen} alt="" className="h-8 rounded-md object-cover" />
          {t("studio.live.seen")}
        </div>
      )}
    </div>
  );

  const words_ = (
    <span className="block text-center">
      <span data-testid="voice-state">{words}</span>
      {state === "listening" && !now.hold && turns.length === 0 && (
        <span className="block pt-1" data-testid="voice-hint">
          {t("studio.live.hint")}
        </span>
      )}
    </span>
  );

  const approvals = !beside && !sheet && waiting.length > 0;
  const notice = (approvals ||
    (now.problem && !reconnecting) ||
    (!stopped &&
      (now.idle || now.notice || offered || bar !== null || refused)) ||
    written) && (
    // what waits for the person may be long: it scrolls rather than pushing the orb away
    <div className="flex max-h-[38dvh] flex-col items-center gap-2 overflow-y-auto">
      {approvals && (
        <div className="w-full">
          <LiveTasks bus={bus} tasks={waiting} />
        </div>
      )}
      {now.problem && !reconnecting && (
        <Alert
          variant="error"
          className="w-full"
          actions={
            secure ? (
              <Button
                size="sm"
                onClick={() => openSecure(secure)}
                data-testid="voice-https"
              >
                {t("studio.live.secure.open")}
              </Button>
            ) : (
              <Button
                size="sm"
                onClick={onReconnect}
                data-testid="voice-reconnect"
              >
                {now.problem === "lost"
                  ? t("studio.live.reconnect")
                  : t("studio.live.retry")}
              </Button>
            )
          }
        >
          {/* i18n-keys: studio.live.problem. */}
          {secure
            ? t("studio.live.secure.why")
            : t(`studio.live.problem.${now.problem}`)}
        </Alert>
      )}
      {now.idle && !stopped && (
        <div className="w-full" data-testid="voice-idle">
          <Alert
            variant="info"
            actions={
              <Button size="sm" onClick={() => void session.wake()}>
                {t("studio.live.idle.resume")}
              </Button>
            }
          >
            {t("studio.live.idle.note")}
          </Alert>
        </div>
      )}
      {now.notice && !stopped && (
        <div className="w-full" data-testid="voice-notice">
          <Alert
            variant={
              now.notice.kind === "ready" || now.notice.kind === "loading"
                ? "info"
                : "warning"
            }
          >
            {/* i18n-keys: studio.live.notice. */}
            {t(`studio.live.notice.${now.notice.kind}`, {
              message: now.notice.detail ?? "",
            })}
          </Alert>
        </div>
      )}
      {written && (
        <div className="w-full" data-testid="voice-written">
          <Alert
            variant="info"
            actions={
              <Button size="sm" variant="outline" onClick={onUndo}>
                {t("studio.live.written.undo")}
              </Button>
            }
          >
            {/* i18n-keys: studio.live.written. */}
            {t(`studio.live.written.${written.kind}`, { text: written.text })}
          </Alert>
        </div>
      )}
      {offered && !stopped && (
        <Button size="sm" variant="outline" asChild>
          <a
            href={`#/${offered}`}
            // the conversation is made small and goes on beside that page
            onClick={onSmall}
            data-testid="voice-open-page"
          >
            <ExternalLink className="size-4" />
            {t("studio.live.openPage", {
              // i18n-keys: shell.page.
              page: t(`shell.page.${offered}`),
            })}
          </a>
        </Button>
      )}
      {bar === "type" && !stopped && (
        <>
          {refused && (
            <p
              className="text-muted-foreground m-0 text-xs"
              data-testid="voice-refused"
            >
              {t("studio.live.type.refused")}
            </p>
          )}
          <TypeBar
            attached={attached}
            onAdd={(files) => void add(files)}
            onClear={() => {
              setAttached(NOTHING);
              setRefused(false);
            }}
            onSend={(text, images) => void session.type(text, images)}
          />
        </>
      )}
      {bar === "hand" && !stopped && (
        <HandOver
          initial={
            [...now.turns].reverse().find((x) => x.role === "user")?.text ?? ""
          }
          kinds={bus.kinds()}
          onSend={(text, kind) => {
            bus.delegate({
              title: text.slice(0, 60),
              instructions: text,
              kind,
              context: dialogue(),
            });
            setBar(null);
          }}
        />
      )}
    </div>
  );

  const controls = (
    <div className="flex flex-col items-center gap-3">
      {now.hold && !stopped && !now.idle && (
        <Button
          size="lg"
          className="w-full max-w-xs touch-none select-none"
          variant={now.hearing ? undefined : "outline"}
          disabled={now.startedAt === null}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            session.press();
          }}
          onPointerUp={() => session.releaseTalk()}
          onPointerCancel={() => session.releaseTalk()}
          {...talk}
          data-testid="voice-talk"
        >
          <Mic className="size-5" />
          {now.hearing ? t("studio.live.talk.release") : t("studio.live.talk")}
        </Button>
      )}
      <CallControls
        // the call covers the window, so its buttons are the large ones
        size="lg"
        {...(stopped
          ? {}
          : {
              microphone: {
                on: !now.muted,
                onChange: (on: boolean) => session.setMuted(!on),
              },
              camera: {
                on: now.picture === "camera",
                onChange: (on: boolean) =>
                  void session.setPicture(on ? "camera" : null),
                disabledReason: cannotSee,
              },
              screen: {
                on: now.picture === "screen",
                onChange: (on: boolean) =>
                  void session.setPicture(on ? "screen" : null),
                disabledReason:
                  cannotSee ??
                  (screenShareAvailable()
                    ? undefined
                    : t("studio.live.noShare")),
              },
              captions: { on: captions, onChange: setCaptions },
              extra: phone
                ? undefined
                : [
                    {
                      key: "type",
                      label: typeLabel,
                      icon: <Keyboard />,
                      pressed: bar === "type",
                      onSelect: () => toggle("type"),
                    },
                    {
                      key: "hand",
                      label: handLabel,
                      icon: <ListPlus />,
                      pressed: bar === "hand",
                      onSelect: () => toggle("hand"),
                    },
                  ],
            })}
        onHangUp={onHangUp}
        labels={callLabels()}
      />
    </div>
  );

  // the newest words get the most room; beside a picture only they are shown
  const room = picture ? 90 : phone ? 150 : 180;
  return (
    <div
      className="flex min-h-0 flex-1"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        if (e.dataTransfer.files.length) void add([...e.dataTransfer.files]);
      }}
      onPaste={(e) => {
        if (bar !== "type" && e.clipboardData.files.length)
          void add([...e.clipboardData.files]);
      }}
    >
      {beside && tasks.length > 0 && (
        // as wide as the tasks at the right while there is room: the orb stays over the middle of the window
        <div aria-hidden="true" className="w-86 min-w-0 shrink-[99]" />
      )}
      <LiveCallShell
        // no fill of its own: the call is one surface to the window's edges, and only cards lie on it
        className="min-w-0 flex-1 basis-144 bg-transparent"
        label={t("studio.live.title")}
        header={header}
        orb={(small) => (
          <AgentOrb
            ref={orb}
            state={state}
            level={level}
            seed={model}
            size={small ? 84 : ORB_SIZE}
            // always a button: AgentOrb draws nothing more if it turns from one into a picture
            onPress={() => session.tap()}
            label={words}
          />
        )}
        status={words_}
        captions={
          captions ? (
            // the shell lays its words side by side: what is said of the captions stands over them
            <div className="flex w-full flex-col items-center gap-2">
              {now.wordless && (
                <p
                  className="text-muted-foreground text-center text-xs"
                  data-testid="voice-duplex-captions"
                >
                  {t("studio.live.duplexCaptions")}
                </p>
              )}
              <LiveCaptions
                max={picture ? 1 : 2}
                captions={turns.slice(-2).map((x, i, all) => ({
                  id: `${turns.length - all.length + i}:${x.id}`,
                  from: x.role === "user" ? "user" : "agent",
                  text: captionTail(
                    (i === all.length - 1 ? last : prior) ||
                      t("studio.live.spoken"),
                    i === all.length - 1 ? room : 64,
                  ),
                  interrupted: x.cut,
                  live:
                    i === all.length - 1 &&
                    (x.role === "user"
                      ? now.hearing
                      : now.activity !== "listening"),
                }))}
                labels={{
                  user: t("studio.live.you"),
                  agent: modelLabel(model),
                  interrupted: t("studio.live.interrupted"),
                }}
              />
            </div>
          ) : undefined
        }
        picture={shown || undefined}
        notice={notice || undefined}
        controls={controls}
      />
      {beside && tasks.length > 0 && (
        <aside
          // a card over the one surface of the call, as high as its tasks: not a second column
          className="border-border bg-card shadow-raised m-3 max-h-[calc(100%-1.5rem)] w-80 shrink-0 self-start overflow-y-auto rounded-[18px] border px-1 py-4"
          aria-label={t("studio.live.task.title")}
        >
          <h3 className="m-0 px-3 pb-2 text-sm font-semibold">
            {t("studio.live.task.title")}
          </h3>
          <LiveTasks bus={bus} tasks={tasks} />
        </aside>
      )}
      {!beside && (
        <Sheet
          open={sheet}
          onClose={() => setSheet(false)}
          title={t("studio.live.task.title")}
          closeLabel={t("studio.live.close")}
        >
          {sheet && <LiveTasks bus={bus} tasks={tasks} />}
        </Sheet>
      )}
      <Sheet
        open={transcript}
        onClose={() => setTranscript(false)}
        title={t("studio.live.transcript.open")}
        closeLabel={t("studio.live.close")}
      >
        {transcript && <Transcript turns={turns} model={model} />}
      </Sheet>
    </div>
  );
}

export const callLabels = () => ({
  group: t("studio.live.controls"),
  mute: t("studio.live.mute"),
  unmute: t("studio.live.unmute"),
  cameraOn: t("studio.live.camera.on"),
  cameraOff: t("studio.live.camera.off"),
  share: t("studio.live.screen.share"),
  stopSharing: t("studio.live.screen.stop"),
  showCaptions: t("studio.live.captions.show"),
  hideCaptions: t("studio.live.captions.hide"),
  hangUp: t("studio.live.hangUp"),
});
