/**
 * The live page in a real browser against a real engine: a microphone and a camera fed from files, both sides
 * recorded as the page played them, and screenshots. Not part of the stubbed browser tests; run by
 * scripts/realmodel/check_live_page.py through the GPU queue.
 *
 *   node browser-real/duplex.mjs <plan.json>
 *
 * Exit 2: the talk never became ready (no socket, a refused one, or a session that is not full duplex). The page's
 * own words, a screenshot and what its sockets did are then written down, and no further talk is worth holding.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { chromium } from "@playwright/test";

const plan = JSON.parse(readFileSync(process.argv[2], "utf8"));

// written into the page before anything runs: what goes over the socket, what sounds and how loud
const observe = () => {
  const log = (window.__log = []);
  const at = () => performance.now() / 1000;
  const b64 = (floats) => {
    const bytes = new Uint8Array(floats.buffer.slice(0));
    let s = "";
    for (let i = 0; i < bytes.length; i += 0x8000)
      s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return btoa(s);
  };
  const sockets = (window.__sockets = []);
  const Socket = window.WebSocket;
  window.WebSocket = class extends Socket {
    constructor(url, protocols) {
      super(url, protocols);
      if (!String(url).includes("/v1/realtime")) return;
      const seen = { url: String(url), opened: false, closed: null };
      sockets.push(seen);
      this.addEventListener("open", () => (seen.opened = true));
      this.addEventListener("close", (e) => (seen.closed = e.code));
      this.addEventListener("message", (m) =>
        log.push({ t: at(), got: JSON.parse(m.data) }),
      );
      const send = this.send.bind(this);
      this.send = (data) => {
        log.push({ t: at(), sent: JSON.parse(data) });
        send(data);
      };
    }
  };
  const start = AudioBufferSourceNode.prototype.start;
  AudioBufferSourceNode.prototype.start = function (when = 0) {
    // in the speaker's own clock: it stands still while the page holds the playback
    const now = this.context.currentTime;
    if (this.buffer)
      log.push({
        t: at(),
        play: {
          at: Math.max(when, now),
          now,
          rate: this.buffer.sampleRate,
          pcm: b64(this.buffer.getChannelData(0)),
        },
      });
    return start.call(this, when);
  };
  for (const [name, held] of [
    ["suspend", true],
    ["resume", false],
  ]) {
    const original = AudioContext.prototype[name];
    AudioContext.prototype[name] = function () {
      log.push({ t: at(), held });
      return original.call(this);
    };
  }
  const stop = AudioBufferSourceNode.prototype.stop;
  AudioBufferSourceNode.prototype.stop = function (...args) {
    log.push({ t: at(), flush: true });
    return stop.apply(this, args);
  };
  const target = AudioParam.prototype.setTargetAtTime;
  AudioParam.prototype.setTargetAtTime = function (value, ...rest) {
    log.push({ t: at(), gain: value });
    return target.call(this, value, ...rest);
  };
};

const browser = await chromium.launch({
  args: [
    "--use-fake-ui-for-media-stream",
    "--use-fake-device-for-media-stream",
    `--use-file-for-fake-audio-capture=${plan.microphone}%noloop`,
    `--use-file-for-fake-video-capture=${plan.camera}`,
    "--autoplay-policy=no-user-gesture-required",
  ],
});
const result = { errors: [], shots: [] };
try {
  const context = await browser.newContext({
    locale: "zh-TW",
    viewport: { width: 1440, height: 900 },
    permissions: ["microphone", "camera"],
  });
  const page = await context.newPage();
  page.on("pageerror", (e) => result.errors.push(String(e)));
  await page.addInitScript(observe);
  await page.addInitScript(
    (choice) =>
      localStorage.setItem("yunshu.live.choice", JSON.stringify(choice)),
    {
      main: plan.model,
      voice: "zh",
      web: false,
      draw: false,
      memory: false,
    },
  );
  await page.goto(`${plan.url}/console/#/playground`, {
    waitUntil: "domcontentloaded",
  });
  await page.getByRole("button", { name: "即時對話", exact: true }).click();
  const call = page.getByTestId("live-call");
  await call.waitFor({ timeout: 60_000 });
  const ready = await page
    .waitForFunction(
      () => window.__log.some((x) => x.got?.type === "x_yunshu.duplex.ready"),
      null,
      {
        timeout: 60_000,
      },
    )
    .then(
      () => true,
      () => false,
    );
  if (!ready) {
    result.notReady = {
      page: (await call.innerText()).slice(0, 800),
      sockets: await page.evaluate(() => window.__sockets),
      events: await page.evaluate(() =>
        window.__log
          .filter((x) => x.got)
          .map((x) => JSON.stringify(x.got).slice(0, 300))
          .slice(0, 20),
      ),
    };
    await page.screenshot({ path: `${plan.out}/${plan.name}-not-ready.png` });
    console.log(`${plan.name}: NOT READY`, JSON.stringify(result.notReady));
    throw new Error("the talk never became ready");
  }
  console.log(`${plan.name}: ready`);
  if (plan.share)
    await call.getByRole("button", { name: plan.share, exact: true }).click();
  // screenshots while the talk goes on: both themes, a desk and a telephone
  await page.waitForTimeout(plan.shootAt * 1000);
  for (const [width, height] of [
    [1440, 900],
    [390, 844],
  ]) {
    await page.setViewportSize({ width, height });
    for (const scheme of ["light", "dark"]) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.waitForTimeout(400);
      const file = `${plan.out}/${plan.name}-${width}-${scheme}.png`;
      await page.screenshot({ path: file });
      result.shots.push(file);
    }
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.waitForTimeout(
    Math.max(0, plan.seconds - plan.shootAt - 4) * 1000,
  );
  result.log = await page.evaluate(() => window.__log);
} catch (e) {
  result.errors.push(String(e));
  result.log = await browser
    .contexts()[0]
    ?.pages()[0]
    ?.evaluate(() => window.__log)
    .catch(() => []);
} finally {
  writeFileSync(`${plan.out}/${plan.name}-page.json`, JSON.stringify(result));
  await browser.close();
}
console.log(`${plan.name}: over, ${result.errors.length} errors`);
if (result.notReady) process.exit(2);
