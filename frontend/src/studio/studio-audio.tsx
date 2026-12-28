import { useCallback, useEffect, useState, useRef } from "react";
import { t } from "../i18n/index.ts";
export { useRecorder } from "../use-recorder.ts";
import { peaks, nextStart } from "./studio-lib";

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
