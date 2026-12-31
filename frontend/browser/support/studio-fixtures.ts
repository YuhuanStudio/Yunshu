import { quietFeed } from "./quiet-feed";
import { deflateSync } from "node:zlib";
import type { Page } from "@playwright/test";

const crc = (buf: Buffer) => {
  let c = ~0;
  for (const b of buf) {
    c ^= b;
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return ~c >>> 0;
};
const chunk = (type: string, data: Buffer) => {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type), data]);
  const sum = Buffer.alloc(4);
  sum.writeUInt32BE(crc(body));
  return Buffer.concat([len, body, sum]);
};

/** A w x h RGBA PNG: a diagonal gradient, with a transparent corner when `alpha`. */
export function gradientPng(w = 256, h = 256, alpha = false): Buffer {
  const raw = Buffer.alloc((w * 4 + 1) * h);
  for (let y = 0; y < h; y++) {
    raw[y * (w * 4 + 1)] = 0;
    for (let x = 0; x < w; x++) {
      const o = y * (w * 4 + 1) + 1 + x * 4;
      raw[o] = (x * 255) / w;
      raw[o + 1] = (y * 255) / h;
      raw[o + 2] = 160;
      raw[o + 3] = alpha && x + y < w / 2 ? 0 : 255;
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", ihdr),
    chunk("IDAT", deflateSync(raw)),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

/** Mono 16-bit PCM of a sine, as raw bytes. */
export function sinePcm(seconds = 1, rate = 24000, hz = 440): Buffer {
  const n = Math.floor(seconds * rate);
  const b = Buffer.alloc(n * 2);
  for (let i = 0; i < n; i++)
    b.writeInt16LE(
      Math.round(
        Math.sin((2 * Math.PI * hz * i) / rate) *
          9000 *
          (0.4 + 0.6 * Math.sin(i / 2500) ** 2),
      ),
      i * 2,
    );
  return b;
}

export function wav(pcm: Buffer, rate = 24000): Buffer {
  const h = Buffer.alloc(44);
  h.write("RIFF", 0);
  h.writeUInt32LE(36 + pcm.length, 4);
  h.write("WAVEfmt ", 8);
  h.writeUInt32LE(16, 16);
  h.writeUInt16LE(1, 20);
  h.writeUInt16LE(1, 22);
  h.writeUInt32LE(rate, 24);
  h.writeUInt32LE(rate * 2, 28);
  h.writeUInt16LE(2, 32);
  h.writeUInt16LE(16, 34);
  h.write("data", 36);
  h.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([h, pcm]);
}

const model = (id: string, kind: string, loaded = true) => ({
  id,
  kind,
  loaded,
  loading: false,
  pinned: false,
  size_gb: 3,
});
export const MODELS = [
  model("Qwen-Image-2.1", "image_gen"),
  model("Kokoro-82M", "tts"),
  model("Whisper-large-v3", "asr"),
  model("GLM-OCR", "ocr"),
  model("MiniMax-H3", "video", false),
  model("Qwen3-Omni", "omni"),
  model("Qwen3-Embedding", "embedding"),
  model("Qwen3-Reranker", "reranker"),
];

const sse = (events: unknown[]) =>
  events
    .map((e) => `data: ${typeof e === "string" ? e : JSON.stringify(e)}\n\n`)
    .join("");

export interface StudioMock {
  /** Image streams never finish while this is set (for the cancel test). */
  hangImages: boolean;
  videoPolls: number;
  videoDeleted: string[];
  /** The class each run was sent with, and every later change: `[id, class]`. */
  classes: [string, string][];
}

/** Routes for every Studio endpoint, answering with the wire shapes the engine uses. */
export async function installStudio(page: Page): Promise<StudioMock> {
  await quietFeed(page);
  const mock: StudioMock = {
    hangImages: false,
    videoPolls: 0,
    videoDeleted: [],
    classes: [],
  };
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.url", location.origin),
  );
  await page.route("**/v1/**", async (route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname.replace(/^.*\/v1/, "/v1");
    const method = req.method();
    if (path === "/v1/yunshu/status")
      return route.fulfill({
        json: {
          object: "yunshu.status",
          version: "fixture",
          state: "ready",
          uptime_s: 100,
          load_error: null,
          models: MODELS,
          memory: { active_gb: 12, cache_gb: 2, peak_gb: 14, total_gb: 64 },
          requests: { active: 0, queued: 0, prefill: 0, decode: 0, items: [] },
          last: null,
          throughput: {
            window_s: 60,
            requests: 0,
            prompt_tokens: 0,
            completion_tokens: 0,
            live_decode_tps: null,
            cold_prefill_tps: null,
            window_decode_tps: null,
          },
        },
      });
    const sent = req.headers()["x-request-id"];
    if (method === "POST" && sent)
      mock.classes.push([
        sent,
        req.headers()["x-yunshu-class"] ?? "interactive",
      ]);
    if (path.startsWith("/v1/requests/")) {
      const id = decodeURIComponent(path.split("/").pop() ?? "");
      if (method === "PATCH")
        mock.classes.push([
          id,
          (req.postDataJSON() as { class: string }).class,
        ]);
      const now =
        id === "video_abc" || mock.classes.some(([x]) => x === id)
          ? mock.classes.at(-1)?.[1]
          : undefined;
      if (!now)
        return route.fulfill({ status: 404, json: { detail: "Not Found" } });
      return route.fulfill({
        json: {
          request_id: id,
          class: now,
          ...(now === "background" ? { queue_reason: "background" } : {}),
        },
      });
    }
    if (path === "/v1/models")
      return route.fulfill({ json: { object: "list", data: [] } });
    if (path === "/v1/models/load")
      return route.fulfill({ json: { ok: true } });
    const png = gradientPng(256, 256).toString("base64");
    if (path === "/v1/images/generations/stream") {
      if (mock.hangImages) return new Promise(() => {});
      return route.fulfill({
        contentType: "text/event-stream",
        body: sse([
          {
            step: 1,
            total_steps: 4,
            progress: 0.25,
            image: gradientPng(64, 64).toString("base64"),
            is_final: false,
            is_preview: true,
          },
          { step: 4, progress: 1, image: png, is_final: true },
          "[DONE]",
        ]),
      });
    }
    if (
      path === "/v1/images/generations" ||
      path === "/v1/images/edits" ||
      path === "/v1/images/variations"
    )
      return route.fulfill({
        json: {
          created: 1,
          data: [{ b64_json: gradientPng(256, 256, true).toString("base64") }],
        },
      });
    if (path === "/v1/audio/voices" && method === "GET")
      return route.fulfill({
        json: {
          object: "list",
          data: [
            { id: "af_heart", object: "voice" },
            { id: "voice_ab12", object: "voice", name: "我的聲音" },
          ],
        },
      });
    if (path === "/v1/audio/speech/stream")
      return route.fulfill({
        contentType: "text/event-stream",
        body: sse([
          { type: "header", sample_rate: 24000 },
          { type: "audio", audio: sinePcm(1).toString("base64"), segment: 0 },
          {
            type: "audio",
            audio: sinePcm(1, 24000, 660).toString("base64"),
            segment: 1,
          },
          { type: "done" },
          "[DONE]",
        ]),
      });
    if (path === "/v1/audio/speech")
      return route.fulfill({
        contentType: "audio/wav",
        body: wav(sinePcm(1.5)),
      });
    if (
      path === "/v1/audio/transcriptions" ||
      path === "/v1/audio/translations"
    )
      return route.fulfill({
        json: {
          text: "你好，歡迎使用雲舒。今天我們來示範轉錄。",
          language: "zh",
          duration: 6,
          segments: [
            { id: 0, start: 0, end: 2, text: "你好，歡迎使用雲舒。" },
            { id: 1, start: 2, end: 6, text: "今天我們來示範轉錄。" },
          ],
        },
      });
    if (path === "/v1/ocr")
      return route.fulfill({
        json: {
          text: "INVOICE 0042\nTotal 128.00",
          model: "GLM-OCR",
          usage: { prompt_tokens: 120, completion_tokens: 8 },
        },
      });
    if (path === "/v1/videos" && method === "POST")
      return route.fulfill({
        json: {
          id: "video_abc",
          object: "video",
          model: "MiniMax-H3",
          status: "queued",
          progress: 0,
          created_at: 1,
          seconds: "5",
          size: "768x448",
        },
      });
    if (path === "/v1/videos/video_abc/content")
      return route.fulfill({
        contentType: "video/mp4",
        body: Buffer.from("not a real mp4"),
      });
    if (path === "/v1/videos/video_abc" && method === "DELETE") {
      mock.videoDeleted.push("video_abc");
      return route.fulfill({ json: { deleted: true } });
    }
    if (path === "/v1/videos/video_abc") {
      mock.videoPolls += 1;
      const done = mock.videoPolls > 3;
      return route.fulfill({
        json: {
          id: "video_abc",
          object: "video",
          model: "MiniMax-H3",
          status: done ? "completed" : "in_progress",
          progress: done ? 100 : mock.videoPolls * 30,
          created_at: 1,
          seconds: "5",
          size: "768x448",
        },
      });
    }
    if (path === "/v1/embeddings")
      return route.fulfill({
        json: {
          data: [
            { embedding: [1, 0, 0] },
            { embedding: [0.1, 1, 0] },
            { embedding: [0.9, 0.1, 0] },
          ],
        },
      });
    if (path === "/v1/rerank")
      return route.fulfill({
        json: {
          results: [
            { index: 1, relevance_score: 0.92 },
            { index: 0, relevance_score: 0.31 },
          ],
        },
      });
    return route.fulfill({ status: 404, json: { detail: "Not Found" } });
  });
  await page.routeWebSocket(/\/v1\/realtime/, (ws) => {
    ws.send(JSON.stringify({ type: "session.created", session: {} }));
    ws.onMessage((m) => {
      const e = JSON.parse(String(m));
      if (e.type === "session.update")
        ws.send(JSON.stringify({ type: "session.updated", session: {} }));
      // as the engine does: nothing was being answered
      if (e.type === "response.cancel")
        ws.send(
          JSON.stringify({
            type: "error",
            error: {
              code: "response_cancel_not_active",
              message: "Cancellation failed: no active response found.",
            },
          }),
        );
    });
  });
  return mock;
}
