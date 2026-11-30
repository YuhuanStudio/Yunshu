import { expect, type Page } from "@playwright/test";
import { pacingVerdict } from "./pacing-verdict.ts";

export { PACING, pacingVerdict } from "./pacing-verdict.ts";

/**
 * Frame pacing that tests our code, not the host. requestAnimationFrame is recorded (a) on an idle blank page in the same browser context
 * right before the scene (the host's own cadence: what this machine can do with nothing to draw) and (b) while the scene runs. The scene must
 * keep a share of the reference rate and have no long frames beyond a bound; there is also a hard floor, so real jank fails on any host.
 * A host that cannot even run the blank page at 20 fps is not measured at all (it fails closed: the timing pass must run at normal priority).
 */
const RAF = `(() => {
  const d = []; let last = performance.now(), on = true;
  const f = (t) => { d.push(t - last); last = t; if (on) requestAnimationFrame(f); };
  requestAnimationFrame(f);
  window.__pace = { stop() { on = false; return d.slice(1); } };
})()`;
export const paceStart = (page: Page) => page.evaluate(RAF);
export const paceStop = (page: Page) =>
  page.evaluate("window.__pace.stop()") as Promise<number[]>;

/** The idle cadence of this host, measured on a blank page (this navigates the page away: call it before the scene loads). */
export async function referencePacing(page: Page, ms = 3000) {
  await page.goto("about:blank");
  await paceStart(page);
  await page.waitForTimeout(ms);
  return paceStop(page);
}

export function expectPacing(scene: number[], ref: number[]) {
  const v = pacingVerdict(scene, ref);
  expect(v.failures, JSON.stringify(v)).toEqual([]);
}
