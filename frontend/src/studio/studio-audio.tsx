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
