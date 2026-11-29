import { defineConfig, devices } from "@playwright/test";
import { TIMING_SPECS } from "./browser/timing-specs";
const port = process.env.PLAYWRIGHT_PORT ?? "18999";
const origin = `http://127.0.0.1:${port}`;
export default defineConfig({
  testDir: "./browser",
  // PLAYWRIGHT_PASS=rest|timing splits the suite: scripts/dev/cpu-heavy runs "rest" at background QoS and "timing" at normal priority, never beside a
  // GPU timing job (frame-count and layout-stability specs fail on E-cores: 171-175 frames recorded against 300 required). Unset: every spec.
  ...(process.env.PLAYWRIGHT_PASS === "timing"
    ? { testMatch: TIMING_SPECS.map((f) => `**/${f}`) }
    : process.env.PLAYWRIGHT_PASS === "rest"
      ? { testIgnore: TIMING_SPECS.map((f) => `**/${f}`) }
      : {}),
  outputDir: process.env.PLAYWRIGHT_OUTPUT_DIR ?? "test-results",
  timeout: 30_000,
  fullyParallel: false,
  workers: 1,
  // GitHub's runner occasionally loses a WebKit process ("internal error"): one retry there, none
  // locally. A test that passes only on retry is reported as flaky (scripts/report-flaky.mjs) and is
  // a defect to root-cause, not a pass to forget.
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI
    ? [["list"], ["json", { outputFile: "playwright-report.json" }]]
    : "list",
  use: {
    baseURL: process.env.PLAYWRIGHT_BASE_URL ?? origin,
    // The default language is zh-TW; specs read its wording unless they set another locale.
    locale: "zh-TW",
    trace: "retain-on-failure",
  },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] } },
    { name: "webkit", use: { ...devices["Desktop Safari"] } },
  ],
  webServer: process.env.PLAYWRIGHT_BASE_URL
    ? undefined
    : {
        // PLAYWRIGHT_SERVE=preview serves the already built bundle (CI builds it just before): the dev server
        // transforms every docs/vendor module on first request, which a 4-core runner does 3x slower than a Mac.
        command: `pnpm exec vite ${process.env.PLAYWRIGHT_SERVE === "preview" ? "preview" : ""} --host 127.0.0.1 --port ${port} --strictPort`,
        url: `${origin}/console/`,
        // Never adopt whatever already answers on the port: the resident console listens on 18999 too, and reusing
        // it ran the suite against a live engine and another build (32 failures, 2026-10-25). Opt in explicitly.
        reuseExistingServer: process.env.PLAYWRIGHT_REUSE === "1",
        timeout: 30_000,
        // The dev/preview server proxies /v1 to a console on 8100 by default. A foreign engine answered there and
        // fed real data into fixture-less requests (7 failures, 2026-11-28): the suite owns its proxy target, a
        // port nothing listens on, unless a run opts in with VITE_CONSOLE_PROXY.
        env: {
          VITE_CONSOLE_PROXY:
            process.env.VITE_CONSOLE_PROXY ?? "http://127.0.0.1:1",
        },
      },
});
