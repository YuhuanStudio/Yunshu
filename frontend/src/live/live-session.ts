/**
 * One live conversation over the engine's Realtime socket: the socket, the microphone, the playback and what state
 * they are in. No React and no DOM of its own: the socket, the audio and the pictures are handed in.
 */
import { floatToPcm16B64, pcm16ToFloat } from "../studio/studio-lib.ts";
import { DuplexWire, isDuplex } from "./duplex-wire.ts";

export type LiveState =
  | "connecting"
  | "listening"
  | "hearing"
  | "thinking"
  | "speaking"
  | "muted"
  | "idle"
  | "error"
  | "ended";

export interface LiveTurn {
  id: string;
  role: "user" | "assistant";
  text: string;
  /** The person spoke over it: only the first part was heard. */
  cut?: boolean;
  /** Said, but never written down: the model heard it and no recognition model was chosen. */
  spoken?: boolean;
}

export type ProblemKind =
  "insecure" | "denied" | "nomic" | "micfailed" | "connect" | "lost";

export type NoticeKind =
  | "released"
  | "loading"
  | "ready"
  | "novoice"
  | "noasr"
  | "transcription"
  | "nofit"
  | "picture"
  | "engine";

/** The three things a view shows, each on its own: they overlap when both sides may talk at once. */
export type MicState = "open" | "muted" | "off";
export type Activity = "listening" | "thinking" | "speaking" | "tool";

export interface LiveSnapshot {
  mic: MicState;
  playing: boolean;
  activity: Activity;
  /** The engine hears the person speaking. */
  hearing: boolean;
  /** Stopped listening after a long silence. */
  idle: boolean;
  /** The engine listens while it speaks: it takes the turns itself. */
  duplex: boolean;
  /** The person's words are not written down, and the view says so. */
  wordless: boolean;
  /** The picture the model was last given. */
  seen: string | null;
  /** One word for the three, for the picture of the voice. */
  state: LiveState;
  /** Why the conversation stopped (state "error"). */
  problem: ProblemKind | null;
  /** Something said beside the conversation, which goes on. */
  notice: { kind: NoticeKind; detail?: string } | null;
  turns: readonly LiveTurn[];
  muted: boolean;
  hold: boolean;
  picture: PictureKind | null;
  /** When the engine took the session, ms; null before. */
  startedAt: number | null;
}

export type PictureKind = "camera" | "screen";

export interface SocketLike {
  readonly readyState: number;
  send(data: string): void;
  close(): void;
  onopen: ((ev?: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  onerror: ((ev?: unknown) => void) | null;
  onclose: ((ev?: unknown) => void) | null;
}

export interface Mic {
  stop(): void;
}

export interface Speaker {
  /** Queue samples (24 kHz mono) after what is queued; says when they start and end on the speaker's clock. */
  play(samples: Float32Array): { start: number; end: number };
  /** The clock of `play`, seconds. */
  now(): number;
  /** Lower (below 1) or restore the voice. */
  duck(gain: number): void;
  /** Pause, keeping the queue; `now` stands still meanwhile. */
  hold(): void;
  release(): void;
  /** Drop everything queued. */
  flush(): void;
  level(): number;
  resume(): void;
  close(): void;
}

export interface Picture {
  /** The frame now, as a scaled JPEG data URI, the same one while nothing has changed; null while there is none. */
  grab(): string | null;
  stop(): void;
  stream: unknown;
}

export interface LiveIO {
  socket(url: string, protocols: string[]): SocketLike;
  microphoneAvailable(): boolean;
  openMic(onChunk: (samples: Float32Array) => void): Promise<Mic>;
  openSpeaker(): Speaker;
  openPicture(kind: PictureKind, onEnd: () => void): Promise<Picture>;
  now?: () => number;
}

/** A function the model may call during a conversation. */
export interface LiveTool {
  name: string;
  description: string;
  /** JSON schema of the arguments. */
  parameters: Record<string, unknown>;
  /** Runs without asking. Leave unset for anything that changes something. */
  safe?: boolean;
  run(args: Record<string, unknown>): Promise<string>;
}

export interface LiveCallRequest {
  callId: string;
  name: string;
  args: Record<string, unknown>;
}

export interface LiveConfig {
  url: string;
  protocols: string[];
  /** The model the session answers with (`?model=`). */
  model: string;
  /** The omni way reads audio and pictures itself. */
  omni: boolean;
  /** The model takes the sound itself (`input_audio_mode: direct`); `asr` then only writes the captions. */
  hear?: boolean;
  /** The speech-recognition model; empty lets the engine choose (an omni model writes its own). */
  asr: string;
  voice: string;
  /** The recognition model that writes the person's words in a full-duplex talk; empty: none. */
  captions?: string;
  /** The speech model that reads the answers out; the engine's first loaded one without it. */
  speech?: string;
  instructions: string;
  hold: boolean;
  /** Earlier messages of a chat, given to the model before the first word. */
  context?: readonly { role: "user" | "assistant"; text: string }[];
  /** Functions offered to the model; none unless given. */
  tools?: readonly LiveTool[];
  /** Asked before a tool that is not `safe` runs. Without it such a call is declined. */
  approve?: (call: LiveCallRequest) => Promise<boolean>;
}

/** Speech longer than this is meant: shorter is a cough, and the voice comes back. */
export const BARGE_MS = 300;
const DUCKED = 0.2;
/** Silence on both sides before something the person did not ask for right now is said. */
export const QUIET_MS = 900;
/** A room that is never quiet: after this long, the engine's voice detection alone decides. */
const NOISY_MS = 5000;
/** Nobody has said anything for this long: the microphone is let go. */
export const IDLE_MS = 3 * 60_000;
/** A shared picture is sent at most this often. */
const FRAME_MS = 1000;
/** A press shorter than this holds no words. */
const TAP_MS = 250;
/** Root mean square above which the microphone is hearing somebody. */
const LOUD = 0.02;
const OPEN = 1;

/** What a 0..1 meter shows for a root mean square, as YunUI's own does. */
export const meterLevel = (rms: number) =>
  Math.min(1, Math.max(0, Math.sqrt(rms) * 1.4 - 0.1));

export function rmsOf(samples: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
  return samples.length ? Math.sqrt(sum / samples.length) : 0;
}

type Json = Record<string, unknown>;
const str = (v: unknown) => (typeof v === "string" ? v : "");
const obj = (v: unknown): Json =>
  v && typeof v === "object" ? (v as Json) : {};

/** The reply being played: what was sent of it and when each piece sounds. */
interface Reply {
  responseId: string;
  itemId: string;
  pieces: { start: number; end: number }[];
  cut: boolean;
}

export class LiveSession {
  private io: LiveIO;
  private config: LiveConfig;
  private socket: SocketLike | null = null;
  private mic: Mic | null = null;
  private speaker: Speaker | null = null;
  private view: Picture | null = null;
  private listeners = new Set<() => void>();
  private snapshot: LiveSnapshot;
  private turns: LiveTurn[] = [];

  private ready = false;
  private ended = false;
  private problem: ProblemKind | null = null;
  private notice: LiveSnapshot["notice"] = null;
  private muted = false;
  private hold: boolean;
  private picture: PictureKind | null = null;
  private startedAt: number | null = null;

  private userSpeaking = false;
  private awaitingReply = false;
  private responseId: string | null = null;
  private reply: Reply | null = null;
  /** Said to the engine after the reply it belongs to is over. */
  private truncateLater: { itemId: string; ms: number } | null = null;
  private dropped = new Set<string>();
  /** Calls of the reply in progress, run when it is over. */
  private calls: LiveCallRequest[] = [];
  private working = false;
  private pendingUser: string | null = null;
  private omniTurn: string | null = null;
  private heldMs = 0;
  private holding = false;
  private pictureItem: string | null = null;
  private pictureCount = 0;
  private seen: string | null = null;
  private sentAt = 0;
  private typed = 0;
  private idle = false;
  private idleTimer: ReturnType<typeof setTimeout> | null = null;
  private micRms = 0;
  private loudAt = 0;
  private spoke = 0;
  private speechStartedMs = 0;
  private barge: ReturnType<typeof setTimeout> | null = null;
  private drain: ReturnType<typeof setTimeout> | null = null;
  private generation = 0;
  /** Set when the engine says its session is full duplex: the turns are then the model's. */
  private duplex: DuplexWire | null = null;
  /** What came in from beside the conversation, waiting for a quiet moment. */
  private news: { text: string; said?: () => void }[] = [];
  private newsTimer: ReturnType<typeof setTimeout> | null = null;
  private newsSince = 0;
  private newsCount = 0;
  /** News sent with a reply asked for, until that reply is heard. */
  private saying: {
    responseId: string | null;
    items: { id: string; text: string; said?: () => void }[];
  } | null = null;

  constructor(config: LiveConfig, io: LiveIO) {
    this.config = config;
    this.io = io;
    this.hold = config.hold;
    this.snapshot = this.compute();
  }

  // ── what the view reads ──

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };
  getSnapshot = () => this.snapshot;

  /** 0..1 of the person's voice and of the model's, each on its own: both may sound at once. */
  micLevel = () => (this.muted ? 0 : meterLevel(this.micRms));
  /**
   * How many times the person has said or typed something. Counted here: a call need not write down the person's words,
   * so the captions cannot be counted.
   */
  spokenTimes = () => this.spoke;
  voiceLevel = () => this.speaker?.level() ?? 0;

  get stream(): unknown {
    return this.view?.stream ?? null;
  }

  private now() {
    return this.io.now?.() ?? Date.now();
  }

  private mixed(activity: Activity): LiveState {
    if (this.problem) return "error";
    if (this.ended) return "ended";
    if (!this.ready) return "connecting";
    if (this.userSpeaking) return "hearing";
    if (activity === "speaking") return "speaking";
    if (activity !== "listening") return "thinking";
    return this.idle ? "idle" : this.muted ? "muted" : "listening";
  }

  private compute(): LiveSnapshot {
    const playing = this.duplex ? this.duplex.playing() : this.playing();
    const activity: Activity = this.duplex
      ? this.duplex.activity()
      : playing
        ? "speaking"
        : this.working
          ? "tool"
          : this.responseId || this.awaitingReply
            ? "thinking"
            : "listening";
    return {
      mic: !this.mic || this.idle ? "off" : this.muted ? "muted" : "open",
      playing,
      activity,
      hearing: this.userSpeaking,
      duplex: !!this.duplex,
      wordless: !!this.duplex && !this.config.captions,
      idle: this.idle,
      seen: this.picture ? this.seen : null,
      state: this.mixed(activity),
      problem: this.problem,
      notice: this.notice,
      turns: this.turns,
      muted: this.muted,
      hold: this.hold,
      picture: this.picture,
      startedAt: this.startedAt,
    };
  }

  private emit() {
    this.snapshot = this.compute();
    this.listeners.forEach((l) => l());
    this.sayNewsSoon();
  }

  // ── what comes from beside the conversation ──

  /** Give the model something to say when nobody is talking; `said` once it has been handed over. */
  tell(text: string, said?: () => void): void {
    if (this.ended) return;
    // the model finds its own moment to speak
    if (this.duplex) return this.duplex.tell(text, said);
    if (!this.news.length) this.newsSince = this.now();
    this.news.push({ text, said });
    this.sayNewsSoon();
  }

  /** A short tone: somebody is being waited for. */
  chime(): void {
    if (this.userSpeaking || !this.speaker) return;
    const tone = new Float32Array(3600);
    for (let i = 0; i < tone.length; i++)
      tone[i] =
        0.15 *
        Math.sin((2 * Math.PI * 880 * i) / 24000) *
        Math.sin((Math.PI * i) / tone.length);
    this.speaker.play(tone);
  }

  private quiet() {
    return (
      this.ready &&
      !this.userSpeaking &&
      !this.holding &&
      !this.responseId &&
      !this.awaitingReply &&
      !this.working &&
      !this.playing() &&
      // the microphone hears somebody before the engine says so
      (this.now() - this.loudAt >= QUIET_MS ||
        this.now() - this.newsSince >= NOISY_MS)
    );
  }

  private sayNewsSoon() {
    // a full-duplex talk takes its news itself
    if (this.duplex || this.newsTimer || !this.news.length || !this.ready)
      return;
    this.newsTimer = setTimeout(() => {
      this.newsTimer = null;
      if (!this.quiet()) return this.sayNewsSoon();
      const items = this.news.splice(0).map((item) => ({
        ...item,
        id: `item_news_${++this.newsCount}`,
      }));
      for (const item of items)
        this.send({
          type: "conversation.item.create",
          item: {
            id: item.id,
            type: "message",
            role: "user",
            content: [{ type: "input_text", text: item.text }],
          },
        });
      this.saying = { responseId: null, items };
      this.send({ type: "response.create" });
      this.awaitingReply = true;
      this.emit();
    }, QUIET_MS);
  }

  /** The reply that says the news was heard: it is delivered, and is not said again. */
  private heard() {
    this.saying?.items.forEach((item) => item.said?.());
    this.saying = null;
  }

  /** The person spoke before any of it sounded: it is said again at the next quiet moment. */
  private sayAgain() {
    const items = this.saying?.items ?? [];
    this.saying = null;
    for (const item of items)
      this.send({ type: "conversation.item.delete", item_id: item.id });
    if (items.length) this.newsSince = this.now();
    this.news.unshift(...items);
  }

  /** Attach the picture as it is now; false when nothing is shared. */
  look(): boolean {
    if (!this.view?.grab()) return false;
    if (this.duplex) this.duplex.forgetFrame();
    else this.sendPicture(true);
    return true;
  }

  private send(event: Json) {
    if (this.socket?.readyState === OPEN)
      this.socket.send(JSON.stringify(event));
  }

  private awake() {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = null;
    if (!this.ready || this.idle) return;
    this.idleTimer = setTimeout(() => {
      this.idleTimer = null;
      if (!this.ready) return;
      // a reply, a task's news or a press keeps it open
      if (this.userSpeaking || this.playing() || this.responseId)
        return this.awake();
      this.idle = true;
      this.send({ type: "input_audio_buffer.clear" });
      this.mic?.stop();
      this.mic = null;
      this.emit();
    }, IDLE_MS);
  }

  /** Listen again after an idle stop. */
  async wake(): Promise<void> {
    if (!this.idle) return;
    const generation = this.generation;
    let mic: Mic;
    try {
      mic = await this.io.openMic((samples) => this.onMic(samples));
    } catch {
      return this.fail("micfailed");
    }
    if (generation !== this.generation) return mic.stop();
    this.mic = mic;
    this.idle = false;
    this.awake();
    this.emit();
  }

  /** Words or pictures given by hand during the conversation; the reply is asked for at once. */
  type(text: string, images: readonly string[] = []): boolean {
    if (!this.ready || (!text.trim() && !images.length)) return false;
    this.spoke++;
    if (this.duplex) {
      this.duplex.show(images);
      this.duplex.type(text);
      if (text.trim()) {
        this.put(`item_typed_${++this.typed}`, "user", () => text.trim());
        this.emit();
      }
      return true;
    }
    this.cut();
    const frame = this.view?.grab();
    const id = `item_typed_${++this.typed}`;
    this.send({
      type: "conversation.item.create",
      item: {
        id,
        type: "message",
        role: "user",
        content: [
          ...[...images, ...(frame ? [frame] : [])].map((image_url) => ({
            type: "input_image",
            image_url,
          })),
          ...(text.trim() ? [{ type: "input_text", text: text.trim() }] : []),
        ],
      },
    });
    if (frame) this.seen = frame;
    this.put(id, "user", () => text.trim());
    this.send({ type: "response.create" });
    this.awaitingReply = true;
    this.awake();
    this.emit();
    return true;
  }

  /** A browser that would not start the sound yet: any press in the view starts it. */
  resume = (): void => this.speaker?.resume();

  // ── starting and ending ──

  async start(): Promise<void> {
    const generation = this.generation;
    if (!this.io.microphoneAvailable()) return this.fail("insecure");
    // made while the click still counts: a browser does not start sound later
    this.speaker = this.io.openSpeaker();
    let mic: Mic;
    try {
      mic = await this.io.openMic((samples) => this.onMic(samples));
    } catch (e) {
      const name = (e as { name?: string } | null)?.name;
      if (generation !== this.generation) return;
      return this.fail(
        name === "NotAllowedError" || name === "SecurityError"
          ? "denied"
          : name === "NotFoundError" || name === "OverconstrainedError"
            ? "nomic"
            : "micfailed",
      );
    }
    // hung up while the browser was still asking
    if (generation !== this.generation) return mic.stop();
    this.mic = mic;
    let socket: SocketLike;
    try {
      socket = this.io.socket(this.config.url, this.config.protocols);
    } catch {
      return this.fail("connect");
    }
    this.socket = socket;
    socket.onmessage = (m) => {
      let event: Json;
      try {
        event = obj(JSON.parse(String(m.data)));
      } catch {
        return;
      }
      this.onEvent(event);
    };
    socket.onclose = () => {
      if (!this.ended && !this.problem)
        this.fail(this.ready ? "lost" : "connect");
    };
    socket.onerror = () => {
      if (!this.ended && !this.problem)
        this.fail(this.ready ? "lost" : "connect");
    };
  }

  /** Hang up: the microphone, the camera, the sound and the socket are let go. */
  end(): void {
    if (this.ended) return;
    this.ended = true;
    this.release();
    this.emit();
  }

  private release() {
    this.generation++;
    this.ready = false;
    this.userSpeaking = false;
    this.awaitingReply = false;
    this.responseId = null;
    this.holding = false;
    this.calls = [];
    this.working = false;
    this.news = [];
    this.saying = null;
    if (this.newsTimer) clearTimeout(this.newsTimer);
    this.newsTimer = null;
    this.clearBarge();
    this.idle = false;
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = null;
    if (this.drain) clearTimeout(this.drain);
    this.drain = null;
    this.mic?.stop();
    this.mic = null;
    this.view?.stop();
    this.view = null;
    this.picture = null;
    this.speaker?.flush();
    this.speaker?.close();
    this.speaker = null;
    this.reply = null;
    this.duplex = null;
    const socket = this.socket;
    this.socket = null;
    if (socket) {
      socket.onopen = socket.onmessage = socket.onclose = null;
      socket.onerror = null;
      socket.close();
    }
  }

  private fail(problem: ProblemKind) {
    this.problem = problem;
    this.release();
    this.emit();
  }

  private turnDetection() {
    if (this.hold) return null;
    return {
      type: "server_vad",
      interrupt_response: true,
      // an omni model reads a picture only from the newest turn: the picture follows the words, then the reply is asked
      create_response: !(this.config.omni && this.picture),
      barge_in_min_ms: BARGE_MS,
    };
  }

  private configure() {
    this.send({
      type: "session.update",
      session: {
        type: "realtime",
        output_modalities: ["audio"],
        ...(this.config.speech
          ? { x_yunshu_speech_model: this.config.speech }
          : {}),
        instructions: this.config.instructions,
        enable_thinking: false,
        // whether the model hears the turn itself or reads a recognition model's words
        input_audio_mode: this.config.hear ? "direct" : "transcript",
        ...(this.config.tools?.length
          ? {
              tools: this.config.tools.map((tool) => ({
                type: "function",
                name: tool.name,
                description: tool.description,
                parameters: tool.parameters,
              })),
              tool_choice: "auto",
            }
          : {}),
        audio: {
          input: {
            format: { type: "audio/pcm", rate: 24000 },
            turn_detection: this.turnDetection(),
            transcription: this.config.asr
              ? { model: this.config.asr }
              : this.config.hear
                ? null
                : {},
          },
          output: { voice: this.config.voice },
        },
      },
    });
  }

  private seed() {
    for (const message of this.config.context ?? [])
      this.send({
        type: "conversation.item.create",
        item: {
          type: "message",
          role: message.role,
          content: [
            {
              type: message.role === "user" ? "input_text" : "output_text",
              text: message.text,
            },
          ],
        },
      });
  }

  // ── the microphone ──

  private onMic(samples: Float32Array) {
    this.micRms = this.muted ? 0 : rmsOf(samples);
    if (this.micRms > LOUD) {
      // a voice after a quiet stretch is one more thing the person said
      if (this.now() - this.loudAt >= QUIET_MS) this.spoke++;
      this.loudAt = this.now();
    }
    // a muted microphone still sends its seconds: silence is what ends a turn
    if (this.duplex)
      return this.duplex.mic(
        this.muted ? new Float32Array(samples.length) : samples,
      );
    if (!this.ready || this.muted || (this.hold && !this.holding)) return;
    if (this.holding) this.heldMs += (samples.length / 24000) * 1000;
    this.send({
      type: "input_audio_buffer.append",
      audio: floatToPcm16B64(samples),
    });
  }

  setMuted(muted: boolean): void {
    if (this.muted === muted) return;
    this.muted = muted;
    // half a sentence would wait for silence that never comes
    if (muted && this.userSpeaking && !this.hold) {
      this.send({ type: "input_audio_buffer.clear" });
      this.userSpeaking = false;
      this.dropTurn(this.pendingUser);
      this.restore();
    }
    this.emit();
  }

  setHold(hold: boolean): void {
    if (this.hold === hold) return;
    this.hold = hold;
    this.holding = false;
    this.userSpeaking = false;
    this.send({ type: "input_audio_buffer.clear" });
    this.sendTurnDetection();
    this.emit();
  }

  private sendTurnDetection() {
    this.send({
      type: "session.update",
      session: {
        type: "realtime",
        audio: { input: { turn_detection: this.turnDetection() } },
      },
    });
  }

  /** Hold-to-talk: the button went down. */
  press(): void {
    if (!this.ready || !this.hold || this.holding || this.idle) return;
    this.awake();
    this.cut();
    this.holding = true;
    this.heldMs = 0;
    this.userSpeaking = true;
    this.speaker?.resume();
    this.emit();
  }

  /** Hold-to-talk: the button came up. */
  releaseTalk(): void {
    if (!this.holding) return;
    this.holding = false;
    this.userSpeaking = false;
    if (this.heldMs < TAP_MS) {
      this.send({ type: "input_audio_buffer.clear" });
      return this.emit();
    }
    this.send({ type: "input_audio_buffer.commit" });
    this.sendPicture();
    this.send({ type: "response.create" });
    this.awaitingReply = true;
    this.emit();
  }

  /** The press on the picture of the voice: stop a reply that is being said, or unmute. */
  tap(): void {
    this.speaker?.resume();
    if (this.muted) return this.setMuted(false);
    if (this.duplex) {
      if (this.duplex.stop()) this.emit();
      return;
    }
    if (this.playing() || this.responseId) {
      this.cut();
      this.emit();
    }
  }

  // ── pictures ──

  async setPicture(kind: PictureKind | null): Promise<void> {
    this.view?.stop();
    this.view = null;
    this.picture = null;
    this.duplex?.forgetFrame();
    if (!kind) {
      this.deletePicture();
      this.sendTurnDetectionIfOmni();
      return this.emit();
    }
    const generation = this.generation;
    let view: Picture;
    try {
      view = await this.io.openPicture(kind, () => void this.setPicture(null));
    } catch (e) {
      // closing the screen chooser is a choice, not a failure
      if ((e as { name?: string } | null)?.name !== "NotAllowedError")
        this.notice = { kind: "picture" };
      this.sendTurnDetectionIfOmni();
      return this.emit();
    }
    if (generation !== this.generation) return view.stop();
    // a second press while the first was still being asked
    (this.view as Picture | null)?.stop();
    this.view = view;
    this.picture = kind;
    this.sendTurnDetectionIfOmni();
    this.emit();
  }

  private sendTurnDetectionIfOmni() {
    if (!this.duplex && this.config.omni && this.ready && !this.hold)
      this.sendTurnDetection();
  }

  private deletePicture() {
    if (!this.pictureItem) return;
    this.send({
      type: "conversation.item.delete",
      item_id: this.pictureItem,
    });
    this.pictureItem = null;
    this.seen = null;
  }

  /**
   * The newest frame, when it has changed. An omni model reads a picture only from the newest turn, so it gets one
   * with every turn.
   */
  private sendPicture(asked = false) {
    const frame = this.view?.grab();
    if (!frame) return;
    if (!asked && !this.config.omni && this.pictureItem) {
      if (frame === this.seen || this.now() - this.sentAt < FRAME_MS) return;
    }
    this.deletePicture();
    this.pictureItem = `item_picture_${++this.pictureCount}`;
    this.seen = frame;
    this.sentAt = this.now();
    this.send({
      type: "conversation.item.create",
      item: {
        id: this.pictureItem,
        type: "message",
        role: "user",
        content: [{ type: "input_image", image_url: frame }],
      },
    });
  }

  // ── captions ──

  private put(
    id: string,
    role: LiveTurn["role"],
    text: (was: string) => string,
  ) {
    const at = this.turns.findIndex((x) => x.id === id);
    if (at < 0) this.turns = [...this.turns, { id, role, text: text("") }];
    else
      this.turns = this.turns.map((x, i) =>
        i === at ? { ...x, text: text(x.text) } : x,
      );
  }
  private dropTurn(id: string | null) {
    this.turns = this.turns.filter((x) => x.id !== id || x.text);
  }
  private markCut(id: string) {
    this.turns = this.turns.map((x) => (x.id === id ? { ...x, cut: true } : x));
  }

  // ── playback and interruption ──

  private playing() {
    const last = this.reply?.pieces.at(-1);
    return (
      !!last &&
      !this.reply?.cut &&
      !!this.speaker &&
      last.end > this.speaker.now()
    );
  }

  /** Milliseconds of the reply that have sounded. */
  private heardMs() {
    if (!this.reply || !this.speaker) return 0;
    const now = this.speaker.now();
    return Math.round(
      this.reply.pieces.reduce(
        (sum, p) => sum + Math.max(0, Math.min(p.end, now) - p.start) * 1000,
        0,
      ),
    );
  }

  private clearBarge() {
    if (this.barge) clearTimeout(this.barge);
    this.barge = null;
  }

  /** The voice comes back: it was only a noise. */
  private restore() {
    this.clearBarge();
    this.speaker?.duck(1);
  }

  /** Stop the reply where it is: the person is speaking over it, or asked for quiet. */
  private cut() {
    this.clearBarge();
    const reply = this.reply;
    const active = !!this.responseId;
    const sounding = this.playing();
    if (!active && !sounding) return this.speaker?.duck(1);
    const heard = this.heardMs();
    this.speaker?.flush();
    this.speaker?.duck(1);
    this.awaitingReply = false;
    if (active) {
      this.dropped.add(this.responseId!);
      this.send({ type: "response.cancel" });
    }
    if (reply && !reply.cut) {
      reply.cut = true;
      this.markCut(reply.itemId);
      if (active) this.truncateLater = { itemId: reply.itemId, ms: heard };
      else this.truncate(reply.itemId, heard);
    }
  }

  private truncate(itemId: string, ms: number) {
    this.send({
      type: "conversation.item.truncate",
      item_id: itemId,
      content_index: 0,
      audio_end_ms: ms,
    });
  }

  private watchDrain() {
    if (this.drain) clearTimeout(this.drain);
    const last = this.reply?.pieces.at(-1);
    if (!last || !this.speaker) return;
    const wait = Math.max(0, last.end - this.speaker.now()) * 1000 + 40;
    this.drain = setTimeout(() => {
      this.drain = null;
      if (this.playing()) this.watchDrain();
      else this.emit();
    }, wait);
  }

  // ── function tools ──

  private async runTool(call: LiveCallRequest): Promise<string> {
    const tool = this.config.tools?.find((x) => x.name === call.name);
    if (!tool) return JSON.stringify({ error: "unknown function" });
    if (!tool.safe && !(await this.config.approve?.(call)))
      return JSON.stringify({ error: "the person declined" });
    try {
      return await tool.run(call.args);
    } catch (e) {
      return JSON.stringify({
        error: e instanceof Error ? e.message : "failed",
      });
    }
  }

  /** Run the calls of a finished reply, hand back what they said, and let the model go on. */
  private async answerCalls(calls: LiveCallRequest[]) {
    const generation = this.generation;
    this.working = true;
    this.emit();
    for (const call of calls) {
      const output = await this.runTool(call);
      if (generation !== this.generation) return;
      this.send({
        type: "conversation.item.create",
        item: {
          type: "function_call_output",
          call_id: call.callId,
          output,
        },
      });
    }
    this.working = false;
    // somebody spoke meanwhile: their turn's reply has the results too
    if (!this.userSpeaking && !this.responseId && !this.awaitingReply) {
      this.send({ type: "response.create" });
      this.awaitingReply = true;
    }
    this.emit();
  }

  // ── what the engine says ──

  private onEvent(e: Json) {
    const type = str(e.type);
    // which contract the session speaks is the engine's word, given first
    if (type === "session.created") {
      if (isDuplex(e)) this.startDuplex();
      else this.configure();
      return;
    }
    // the person's captions are written down by the turn talk's own code
    const caption = type.startsWith(
      "conversation.item.input_audio_transcription.",
    );
    if (this.duplex && !caption) return this.onDuplex(e, type);
    switch (type) {
      case "session.updated": {
        const models = str(e.x_yunshu_models);
        if (models === "released" || models === "loading" || models === "ready")
          this.notice = { kind: models };
        const modalities = obj(e.session).output_modalities;
        if (Array.isArray(modalities) && !modalities.includes("audio"))
          this.notice = { kind: "novoice" };
        if (!this.ready) {
          this.ready = true;
          this.startedAt = this.now();
          this.seed();
          this.awake();
        }
        break;
      }
      case "input_audio_buffer.speech_started": {
        const id = str(e.item_id);
        this.pendingUser = id;
        this.userSpeaking = true;
        this.awake();
        this.awaitingReply = false;
        this.speechStartedMs = Number(e.audio_start_ms) || 0;
        this.put(id, "user", (t) => t);
        if (this.playing() || this.responseId) {
          this.speaker?.duck(DUCKED);
          this.clearBarge();
          this.barge = setTimeout(() => {
            this.barge = null;
            // still heard at the end of the wait: it is speech. Else the stop event decides.
            if (this.now() - this.loudAt < BARGE_MS / 2) {
              this.cut();
              this.emit();
            }
          }, BARGE_MS);
        }
        if (!this.config.omni) this.sendPicture();
        break;
      }
      case "input_audio_buffer.speech_stopped": {
        this.userSpeaking = false;
        if (this.barge || this.playing()) {
          const lasted = Number(e.audio_end_ms) - this.speechStartedMs;
          if (lasted < BARGE_MS) {
            this.restore();
            this.dropTurn(str(e.item_id));
            break;
          }
          this.cut();
        }
        break;
      }
      case "input_audio_buffer.committed": {
        const id = str(e.item_id);
        this.put(id, "user", (t) => t);
        if (this.config.hear && !this.config.asr)
          this.turns = this.turns.map((x) =>
            x.id === id ? { ...x, spoken: true } : x,
          );
        this.awaitingReply = true;
        if (this.config.omni && this.picture && !this.hold) this.omniTurn = id;
        break;
      }
      case "conversation.item.added":
      case "conversation.item.created": {
        const item = obj(e.item);
        if (this.omniTurn && str(item.id) === this.omniTurn) {
          this.omniTurn = null;
          this.sendPicture();
          this.send({ type: "response.create" });
        }
        break;
      }
      case "conversation.item.input_audio_transcription.delta":
        this.put(str(e.item_id), "user", (t) => t + str(e.delta));
        break;
      case "conversation.item.input_audio_transcription.completed": {
        const text = str(e.transcript).trim();
        const id = str(e.item_id);
        if (text) this.put(id, "user", () => text);
        else {
          this.turns = this.turns.filter((x) => x.id !== id);
          // nothing was said: no reply comes
          if (!this.responseId) this.awaitingReply = false;
        }
        break;
      }
      case "conversation.item.input_audio_transcription.failed":
        this.turns = this.turns.filter((x) => x.id !== str(e.item_id));
        this.awaitingReply = false;
        this.notice = { kind: "transcription" };
        break;
      case "response.created": {
        this.awake();
        this.responseId = str(obj(e.response).id) || "response";
        this.awaitingReply = false;
        if (this.saying) this.saying.responseId ??= this.responseId;
        break;
      }
      case "response.output_audio_transcript.delta":
      case "response.output_text.delta": {
        if (this.dropped.has(str(e.response_id))) return;
        this.put(str(e.item_id), "assistant", (t) => t + str(e.delta));
        break;
      }
      case "response.output_audio.delta": {
        const responseId = str(e.response_id);
        if (this.dropped.has(responseId) || !this.speaker) return;
        if (this.reply?.responseId !== responseId)
          this.reply = {
            responseId,
            itemId: str(e.item_id),
            pieces: [],
            cut: false,
          };
        this.reply.pieces.push(this.speaker.play(pcm16ToFloat(str(e.delta))));
        // playing is delivered
        if (this.saying?.responseId === responseId) this.heard();
        this.watchDrain();
        break;
      }
      case "response.function_call_arguments.done": {
        if (this.dropped.has(str(e.response_id))) return;
        let args: Json = {};
        try {
          args = obj(JSON.parse(str(e.arguments) || "{}"));
        } catch {
          /* the handler sees no arguments */
        }
        this.calls.push({ callId: str(e.call_id), name: str(e.name), args });
        return;
      }
      case "output_audio_buffer.cleared":
        // the engine cut the reply: what is queued here goes too
        if (this.reply?.responseId === str(e.response_id) && !this.reply.cut) {
          this.cut();
        }
        break;
      case "response.done": {
        const response = obj(e.response);
        const id = str(response.id);
        if (response.status === "cancelled" && !this.dropped.has(id)) {
          if (this.reply?.responseId === id && !this.reply.cut) this.cut();
          else this.dropped.add(id);
        }
        if (this.responseId === id || !id) this.responseId = null;
        // a reply that had no sound: read is heard; cut before it sounded is not
        if (this.saying && (this.saying.responseId ?? id) === id) {
          if (response.status === "completed") this.heard();
          else this.sayAgain();
        }
        const later = this.truncateLater;
        if (later) {
          this.truncateLater = null;
          this.truncate(later.itemId, later.ms);
        }
        const calls = this.calls;
        this.calls = [];
        if (calls.length && response.status === "completed")
          void this.answerCalls(calls);
        break;
      }
      case "error":
        if (!this.onError(obj(e.error))) return;
        break;
      default:
        return;
    }
    this.emit();
  }

  // ── a full-duplex session ──

  private startDuplex() {
    this.hold = false;
    const context = (this.config.context ?? [])
      .map((m) => `${m.role}: ${m.text}`)
      .join("\n");
    this.duplex = new DuplexWire(
      {
        instructions: [
          this.config.instructions,
          context ? `Earlier in this chat:\n${context}` : "",
        ]
          .filter(Boolean)
          .join("\n\n"),
        voice: this.config.voice,
        captions: this.config.captions,
        tools: (this.config.tools ?? []).map((tool) => ({
          name: tool.name,
          description: tool.description,
          parameters: tool.parameters,
        })),
      },
      {
        send: (event) => this.send(event),
        play: (samples) => this.speaker!.play(samples),
        now: () => this.speaker?.now() ?? 0,
        flush: () => this.speaker?.flush(),
        duck: (gain) => this.speaker?.duck(gain),
        hold: () => this.speaker?.hold(),
        release: () => this.speaker?.release(),
        caption: (id, delta) => this.put(id, "assistant", (t) => t + delta),
        markCut: (id) => this.markCut(id),
        frame: () => {
          const frame = this.view?.grab() ?? null;
          if (frame) this.seen = frame;
          return frame;
        },
        runTool: (name, args, callId) => this.runTool({ callId, name, args }),
        decode: pcm16ToFloat,
        encode: floatToPcm16B64,
        changed: () => this.emit(),
        ended: (reason) => {
          this.notice = { kind: "engine", detail: reason };
          this.fail("lost");
        },
      },
    );
    this.duplex.configure();
    // what came in before the engine said which talk this is
    if (this.newsTimer) clearTimeout(this.newsTimer);
    this.newsTimer = null;
    for (const item of this.news.splice(0))
      this.duplex.tell(item.text, item.said);
    this.emit();
  }

  private onDuplex(e: Json, type: string) {
    if (type === "error" && str(obj(e.error).code) !== "duplex_ended") {
      if (this.onError(obj(e.error))) this.emit();
      return;
    }
    // no idle stop here: the model may be watching the picture for something to say
    if (type === "x_yunshu.duplex.ready" && !this.ready) {
      this.ready = true;
      this.startedAt = this.now();
    }
    this.duplex!.event(e);
  }

  /** False for an error that needs no word. */
  private onError(error: Json): boolean {
    const code = str(error.code);
    const message = str(error.message);
    if (
      code === "response_cancel_not_active" ||
      code === "input_audio_buffer_commit_empty" ||
      message === "Response already in progress" ||
      // a picture or a cut reply the engine has already let go
      /^Item .+ not found$/.test(message)
    ) {
      if (code === "input_audio_buffer_commit_empty")
        this.awaitingReply = false;
      return code === "input_audio_buffer_commit_empty";
    }
    this.awaitingReply = false;
    this.notice =
      code === "no_asr_engine"
        ? { kind: "noasr" }
        : code === "transcription_failed"
          ? { kind: "transcription" }
          : code === "session_models_do_not_fit"
            ? { kind: "nofit" }
            : { kind: "engine", detail: message };
    return true;
  }
}
