import { useCallback, useEffect, useState, type Ref, useRef } from "react";
import { Button, Slider } from "@yuhuanowo/yunui";
import { Pause, Play } from "lucide-react";
import { t } from "../i18n/index.ts";
import { clock, peaks, nextStart } from "./studio-lib";
import { microphoneAvailable } from "../secure-context.ts";

/** Microphone recording in the browser: `start()` asks for the mic, `stop()` resolves with the clip. */
export function useRecorder() {
  const rec = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);
  const timer = useRef<number | undefined>(undefined);
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const finish = useRef<((b: Blob) => void) | null>(null);
  const alive = useRef(true);

  const start = useCallback(async () => {
    setError(null);
    if (!microphoneAvailable()) {
      setError("insecure");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (!alive.current) {
        // closed while the browser was still asking
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      const mr = new MediaRecorder(stream);
      chunks.current = [];
      mr.ondataavailable = (e) => e.data.size && chunks.current.push(e.data);
      mr.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        window.clearInterval(timer.current);
        setRecording(false);
        finish.current?.(new Blob(chunks.current, { type: mr.mimeType || "audio/webm" }));
        finish.current = null;
      };
      rec.current = mr;
      mr.start();
      setSeconds(0);
      setRecording(true);
      timer.current = window.setInterval(() => setSeconds((s) => s + 1), 1000);
    } catch (e) {
      setError(e instanceof Error ? e.name : "error");
    }
  }, []);
  const stop = useCallback(
    () =>
      new Promise<Blob | null>((resolve) => {
        if (!rec.current || rec.current.state === "inactive") return resolve(null);
        finish.current = resolve;
        rec.current.stop();
      }),
    [],
  );
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
      window.clearInterval(timer.current);
      if (rec.current?.state === "recording") rec.current.stop();
    };
  }, []);
  return { recording, seconds, error, start, stop };
}

/** Peaks of an audio blob for the waveform strip (decoded in the browser; empty when it cannot be decoded). */
export async function blobPeaks(blob: Blob, bars: number): Promise<{ peaks: number[]; duration: number }> {
  try {
    const ctx = new AudioContext();
    try {
      const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
      return { peaks: peaks(buf.getChannelData(0), bars), duration: buf.duration };
    } finally {
      void ctx.close();
    }
  } catch {
    return { peaks: [], duration: 0 };
  }
}

/** A waveform strip: bars from peaks, a playhead, and a click or arrow keys to seek. */
export function Waveform({
  peaks: bars,
  progress,
  onSeek,
  label,
}: {
  peaks: number[];
  /** 0..1 */
  progress: number;
  onSeek: (fraction: number) => void;
  label: string;
}) {
  return (
    <div
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(progress * 100)}
      data-testid="waveform"
      className="relative flex h-16 w-full cursor-pointer items-center gap-px rounded-md border border-border bg-muted/30 px-1"
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        onSeek(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)));
      }}
      onKeyDown={(e) => {
        if (e.key === "ArrowRight") onSeek(Math.min(1, progress + 0.05));
        if (e.key === "ArrowLeft") onSeek(Math.max(0, progress - 0.05));
      }}
    >
      {bars.map((p, i) => (
        <span
          key={i}
          className={`w-full min-w-px rounded-full ${i / bars.length <= progress ? "bg-foreground" : "bg-muted-foreground/40"}`}
          style={{ height: `${Math.max(4, p * 100)}%` }}
        />
      ))}
    </div>
  );
}

/** Plays raw float chunks as they arrive (the stream is PCM16 at the model's own rate). */
export class StreamPlayer {
  private ctx: AudioContext | null = null;
  private cursor = 0;
  private sources: AudioBufferSourceNode[] = [];
  constructor(private rate: number) {}
  setRate(rate: number) {
    this.rate = rate;
  }
  push(samples: Float32Array) {
    this.ctx ??= new AudioContext({ sampleRate: this.rate });
    const buf = this.ctx.createBuffer(1, samples.length, this.rate);
    buf.copyToChannel(new Float32Array(samples), 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);
    const at = nextStart(this.ctx.currentTime, this.cursor);
    src.start(at);
    this.cursor = at + buf.duration;
    this.sources.push(src);
  }
  /** Seconds of audio still queued ahead of now. */
  get queued() {
    return this.ctx ? Math.max(0, this.cursor - this.ctx.currentTime) : 0;
  }
  stop() {
    this.sources.forEach((s) => {
      try {
        s.stop();
      } catch {
        /* already ended */
      }
    });
    this.sources = [];
    void this.ctx?.close();
    this.ctx = null;
  }
}

/** Play or pause, a seek slider and the time: a small player over one hidden audio element. `audioRef` gives the page the element to seek; `onTime` reports the position. */
export function ClipPlayer({
  src,
  audioRef,
  onTime,
  testId,
}: {
  src: string;
  audioRef?: Ref<HTMLAudioElement>;
  onTime?: (seconds: number) => void;
  testId?: string;
}) {
  const own = useRef<HTMLAudioElement | null>(null);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const bind = (el: HTMLAudioElement | null) => {
    own.current = el;
    if (typeof audioRef === "function") audioRef(el);
    else if (audioRef) (audioRef as { current: HTMLAudioElement | null }).current = el;
  };
  return (
    <div className="flex items-center gap-3">
      <audio
        ref={bind}
        src={src}
        data-testid={testId}
        onTimeUpdate={(e) => {
          setTime(e.currentTarget.currentTime);
          onTime?.(e.currentTarget.currentTime);
        }}
        onLoadedMetadata={(e) => setDuration(Number.isFinite(e.currentTarget.duration) ? e.currentTarget.duration : 0)}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
      />
      <Button size="icon" className="shrink-0" variant="outline" aria-label={playing ? t("studio.pause") : t("studio.play")} onClick={() => (playing ? own.current?.pause() : void own.current?.play())}>
        {playing ? <Pause className="size-4" /> : <Play className="size-4" />}
      </Button>
      <Slider
        className="min-w-0 flex-1"
        min={0}
        max={Math.max(duration, 0.1)}
        step={0.1}
        value={[Math.min(time, duration || 0)]}
        onValueChange={(v) => own.current && (own.current.currentTime = v[0] ?? 0)}
        label={t("studio.seek")}
      />
      <span className="w-24 shrink-0 text-right font-mono text-xs tabular-nums text-muted-foreground">
        {clock(time)} / {clock(duration)}
      </span>
    </div>
  );
}
