/**
 * The live page's adapter for an engine whose Realtime session is full duplex (`x_yunshu_duplex` in
 * `session.created`). The model decides its own turns: no voice detection here and no push to talk. It only moves
 * what the wire carries; the microphone, the speaker, the captions and the tools are handed in.
 */
type Json = Record<string, unknown>;
const str = (v: unknown) => (typeof v === "string" ? v : "");
const obj = (v: unknown): Json =>
  v && typeof v === "object" ? (v as Json) : {};

export const RATE = 24000;
/** Root mean square above which the microphone is hearing somebody (the turn adapter's measure). */
const LOUD = 0.02;
const DUCKED = 0.2;
/** Quiet this long and the voice comes back to full. */
const RESTORE_S = 0.6;
/** A voice that goes on this long holds the playback: a cough or "mm" is over before. */
const HOLD_AFTER_S = 0.6;
/** The model is given this long to end its turn; then the reply goes on from where it was held. */
const HOLD_S = 2;
/** The pause after "Stop," or "Hold on." does not end a voice. */
const GAP_S = 0.5;
/** A sound that did not stop the model holds nothing again until it has fallen once, or for this long. */
const AGAIN_S = 10;
/** The engine holds at most two seconds that it has not taken yet. */
const MAX_AHEAD = 2;

export interface DuplexHost {
  send(event: Json): void;
  /** Queue 24 kHz mono samples; when they start and end on the speaker's clock. */
  play(samples: Float32Array): { start: number; end: number };
  now(): number;
  flush(): void;
  /** Lower (below 1) or restore the voice. */
  duck(gain: number): void;
  /** Pause the speaker, keeping what is queued and its clock; and go on. */
  hold(): void;
  release(): void;
  /** Append to the assistant's caption `id`. */
  caption(id: string, delta: string): void;
  /** The person cut it: only the first part was heard. */
  markCut(id: string): void;
  /** The frame now; the same string while nothing changed; null without a camera or screen. */
  frame(): string | null;
  /** Run a function the model called (the task bus and its approvals are behind this). */
  runTool(name: string, args: Json, callId: string): Promise<string>;
  decode(base64: string): Float32Array;
  encode(samples: Float32Array): string;
  changed(): void;
  /** The engine ended the talk: nothing more comes; a new session is the only way on. */
  ended(reason: string): void;
}

export interface DuplexSettings {
  instructions: string;
  voice: string;
  /** The recognition model that writes down the person's words; empty or absent: none. */
  captions?: string;
  tools: readonly { name: string; description: string; parameters: Json }[];
}

/** Whether this `session.created` speaks the duplex contract: the engine's word, never a model's name. */
export const isDuplex = (created: Json) =>
  !!obj(created.session).x_yunshu_duplex;

/** Something from beside the talk on its way into it. */
interface News {
  text: string;
  said?: () => void;
  state: "waiting" | "sent" | "taken";
  /** The reply that began after the engine took it: hearing that one is hearing this. */
  response?: string;
}

interface Reply {
  responseId: string;
  itemId: string;
  pieces: { start: number; end: number }[];
}

export class DuplexWire {
  private host: DuplexHost;
  private settings: DuplexSettings;
  ready = false;
  /** The engine is behind by two seconds and sound is not being sent: show it, do not queue it. */
  behind = false;
  private sentSamples = 0;
  private takenSeconds = 0;
  private reply: Reply | null = null;
  private generating: string | null = null;
  private dropped = new Set<string>();
  private truncateLater: { itemId: string; ms: number } | null = null;
  private working = 0;
  private lastFrame: string | null = null;
  /** Pictures given by hand, sent before the shared one. */
  private given: string[] = [];
  private frames = 0;
  private dead = false;
  private ducked = false;
  private loudAt = 0;
  /** How long the voice at the microphone has been going on, and how long it has been quiet since. */
  private voice = 0;
  private quiet = 0;
  /** Seconds of sound the microphone has handed in: a clock that runs while the speaker's is held. */
  private heardS = 0;
  /** The playback is paused, its queue kept, until the model has decided: since when. */
  private held: number | null = null;
  /** The sound at the microphone was not meant: it holds nothing again before this, unless it falls first. */
  private letGoUntil = 0;
  private typed = 0;
  private news: News[] = [];

  constructor(settings: DuplexSettings, host: DuplexHost) {
    this.settings = settings;
    this.host = host;
  }

  configure(): void {
    const { instructions, voice, tools, captions } = this.settings;
    this.host.send({
      type: "session.update",
      session: {
        type: "realtime",
        output_modalities: ["audio"],
        instructions,
        ...(tools.length
          ? {
              tools: tools.map((t) => ({ type: "function", ...t })),
              tool_choice: "auto",
            }
          : {}),
        audio: {
          input: {
            format: { type: "audio/pcm", rate: RATE },
            turn_detection: null,
            transcription: captions ? { model: captions } : null,
          },
          output: { voice },
        },
      },
    });
  }

  // ── the three states, each on its own ──

  playing(): boolean {
    const last = this.reply?.pieces.at(-1);
    return !!last && last.end > this.host.now();
  }

  activity(): "listening" | "speaking" | "tool" {
    return this.playing() || this.generating
      ? "speaking"
      : this.working
        ? "tool"
        : "listening";
  }

  // ── what goes to the engine ──

  /** 24 kHz microphone samples; a muted microphone hands in zeros, since silence is what ends a turn. */
  mic(samples: Float32Array): void {
    if (!this.ready || this.dead) return;
    this.listen(samples);
    this.behind =
      (this.sentSamples + samples.length) / RATE - this.takenSeconds >
      MAX_AHEAD + 1;
    if (this.behind) return;
    const before = Math.floor(this.sentSamples / RATE);
    this.sentSamples += samples.length;
    // the picture goes with the second that this piece completes
    if (Math.floor(this.sentSamples / RATE) > before) this.picture();
    this.host.send({
      type: "input_audio_buffer.append",
      audio: this.host.encode(samples),
    });
  }

  /**
   * A voice over the reply lowers it at once and, when it goes on, holds it; the model decides what it was. It ends
   * its turn when the person was meant (about a second after their first sound): then the queue is dropped. It goes
   * on when it was a television or somebody else: then the reply goes on from where it was held. Nothing is told to
   * the engine but the place that was heard, and nothing is cancelled. The browser's echo cancelling keeps its own
   * voice out of this.
   */
  private listen(samples: Float32Array): void {
    let sum = 0;
    for (const v of samples) sum += v * v;
    const loud = samples.length > 0 && Math.sqrt(sum / samples.length) > LOUD;
    const seconds = samples.length / RATE;
    this.heardS += seconds;
    if (loud) {
      this.loudAt = this.heardS;
      this.voice += seconds + this.quiet;
      this.quiet = 0;
    } else if (this.voice && (this.quiet += seconds) > GAP_S) {
      this.voice = this.quiet = 0;
      this.letGoUntil = 0;
    }
    if (this.held !== null) {
      if (this.heardS - this.held >= HOLD_S) this.goOn();
      return;
    }
    if (this.heardS < this.letGoUntil) return;
    if (this.voice >= HOLD_AFTER_S && this.playing()) {
      this.held = this.heardS;
      this.host.hold();
      return;
    }
    const lower = loud
      ? this.playing()
      : this.ducked && this.heardS - this.loudAt < RESTORE_S;
    if (lower === this.ducked) return;
    this.ducked = lower;
    this.host.duck(lower ? DUCKED : 1);
  }

  /** It was not meant: the reply goes on from where it was held, and the same sound holds it no second time. */
  private goOn(): void {
    this.letGoUntil = this.heardS + AGAIN_S;
    this.lift();
  }

  private lift(): void {
    if (this.held !== null) this.host.release();
    this.held = null;
    this.ducked = false;
    this.host.duck(1);
  }

  /** The model ended its turn while held, or began another: drop what is queued and say how far it was heard. */
  private giveWay(): void {
    const reply = this.reply!;
    const ms = this.heardMs();
    this.dropped.add(reply.responseId);
    this.host.flush();
    this.lift();
    this.host.markCut(reply.itemId);
    this.reply = null;
    this.truncate(reply.itemId, ms);
  }

  /** Words typed during the talk; the model takes them with its next second. */
  type(text: string): boolean {
    if (!this.ready || this.dead || !text.trim()) return false;
    this.host.send({
      type: "conversation.item.create",
      item: {
        id: `typed_${++this.typed}`,
        type: "message",
        role: "user",
        content: [{ type: "input_text", text: text.trim() }],
      },
    });
    return true;
  }

  /**
   * Something from beside the talk that is no tool result, such as a background task that finished. It waits for the
   * talk to be ready, is sent once, and `said` is called when a reply that began after the engine took it is heard.
   * A talk that ends first never calls it, so whoever holds the news gives it to the next one.
   */
  tell(text: string, said?: () => void): void {
    if (this.dead || !text.trim()) return;
    this.news.push({ text: text.trim(), said, state: "waiting" });
    this.deliver();
  }

  private deliver(): void {
    if (!this.ready || this.dead) return;
    for (const item of this.news) {
      if (item.state !== "waiting") continue;
      item.state = "sent";
      this.host.send({
        type: "x_yunshu.duplex.app_event",
        kind: "task",
        text: item.text,
      });
    }
  }

  private heardNews(responseId: string): void {
    const heard = this.news.filter((item) => item.response === responseId);
    if (!heard.length) return;
    this.news = this.news.filter((item) => item.response !== responseId);
    for (const item of heard) item.said?.();
  }

  private picture(): void {
    let frame = this.given.shift();
    if (!frame) {
      const shared = this.host.frame();
      if (!shared || shared === this.lastFrame) return;
      frame = this.lastFrame = shared;
    }
    this.host.send({
      type: "conversation.item.create",
      item: {
        id: `frame_${++this.frames}`,
        type: "message",
        role: "user",
        content: [{ type: "input_image", image_url: frame }],
      },
    });
  }

  /** Pictures given by hand: one goes with each of the next seconds. */
  show(images: readonly string[]): void {
    this.given.push(...images);
  }

  /** Sharing stopped: the next one is new, even if it looks the same. */
  forgetFrame(): void {
    this.lastFrame = null;
  }

  // ── stopping ──

  private heardMs(): number {
    const now = this.host.now();
    return Math.round(
      (this.reply?.pieces ?? []).reduce(
        (sum, p) => sum + Math.max(0, Math.min(p.end, now) - p.start) * 1000,
        0,
      ),
    );
  }

  /** The person asked for quiet: stop the speaker, then the engine, then say how far it was heard. */
  stop(): boolean {
    const reply = this.reply;
    const active = this.generating;
    if (!active && !this.playing()) return false;
    const ms = this.heardMs();
    this.host.flush();
    this.lift();
    if (active) {
      this.dropped.add(active);
      this.host.send({ type: "response.cancel" });
    }
    if (reply) {
      this.host.markCut(reply.itemId);
      this.reply = null;
      if (active === reply.responseId)
        this.truncateLater = { itemId: reply.itemId, ms };
      else this.truncate(reply.itemId, ms);
    }
    this.host.changed();
    return true;
  }

  private truncate(itemId: string, ms: number): void {
    this.host.send({
      type: "conversation.item.truncate",
      item_id: itemId,
      content_index: 0,
      audio_end_ms: ms,
    });
  }

  // ── what the engine says ──

  event(e: Json): void {
    if (this.dead) return;
    switch (str(e.type)) {
      case "session.updated":
        if (!this.ready) this.host.send({ type: "response.create" });
        return;
      case "x_yunshu.duplex.ready":
        this.ready = true;
        this.deliver();
        break;
      case "x_yunshu.duplex.app_event.added": {
        const item = this.news.find((x) => x.state === "sent");
        if (item) item.state = "taken";
        return;
      }
      case "x_yunshu.duplex.step":
        // once a second: also how the view learns that the sound has run out
        this.takenSeconds = Number(e.index) || this.takenSeconds;
        break;
      case "response.created":
        // a new reply while the old one is held answers the person
        if (this.held !== null && this.reply) this.giveWay();
        this.generating = str(obj(e.response).id);
        for (const item of this.news)
          if (item.state === "taken") item.response ??= this.generating;
        break;
      case "response.output_audio.delta": {
        const responseId = str(e.response_id);
        if (this.dropped.has(responseId)) return;
        if (this.reply?.responseId !== responseId)
          this.reply = { responseId, itemId: str(e.item_id), pieces: [] };
        this.reply.pieces.push(this.host.play(this.host.decode(str(e.delta))));
        this.heardNews(responseId);
        break;
      }
      case "response.output_audio_transcript.delta":
        if (this.dropped.has(str(e.response_id))) return;
        this.host.caption(str(e.item_id), str(e.delta));
        break;
      case "response.function_call_arguments.done":
        // a call written before a stop is still the model's: it gets its answer
        void this.call(str(e.name), str(e.arguments), str(e.call_id));
        return;
      case "response.done": {
        const over = str(obj(e.response).id);
        // a reply that was never heard told nothing: the next one may
        for (const item of this.news)
          if (item.response === over) item.response = undefined;
        if (this.generating === over) this.generating = null;
        const later = this.truncateLater;
        if (later) {
          this.truncateLater = null;
          this.truncate(later.itemId, later.ms);
        }
        // the model ended its turn while the reply was held: the person was meant
        if (this.held !== null && this.reply?.responseId === over)
          this.giveWay();
        break;
      }
      case "error": {
        const error = obj(e.error);
        if (str(error.code) !== "duplex_ended") return;
        this.dead = true;
        this.ready = false;
        this.host.flush();
        this.lift();
        this.host.ended(str(error.message));
        break;
      }
      default:
        return;
    }
    this.host.changed();
  }

  private async call(
    name: string,
    text: string,
    callId: string,
  ): Promise<void> {
    let args: Json = {};
    try {
      args = obj(JSON.parse(text || "{}"));
    } catch {
      /* the handler sees no arguments */
    }
    this.working++;
    this.host.changed();
    let output: string;
    try {
      output = await this.host.runTool(name, args, callId);
    } catch (e) {
      output = JSON.stringify({
        error: e instanceof Error ? e.message : "failed",
      });
    }
    this.working--;
    if (!this.dead)
      this.host.send({
        type: "conversation.item.create",
        item: {
          type: "function_call_output",
          call_id: callId,
          output: output.slice(0, 65536),
        },
      });
    this.host.changed();
  }
}
