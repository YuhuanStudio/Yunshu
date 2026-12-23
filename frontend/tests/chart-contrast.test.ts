import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

/** The series colours a chart draws lines in must stand out from a white card (WCAG 1.4.11, 3:1). */
const luminance = (hex: string) => {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const read = (path: string) =>
  readFileSync(new URL(path, import.meta.url), "utf8");
/** The first block that defines the series colours: the light one. */
const lightBlock = (css: string) => {
  const from = css.indexOf("--chart-1:");
  return css.slice(from, css.indexOf("}", from));
};
const yunui = read("../node_modules/@yuhuanowo/yunui/styles/yunui.css");
const app = read("../src/styles.css");

test("light-theme series colours 1 to 3 are at least 3:1 on white", () => {
  const colours: Record<string, string> = {};
  // YunUI's light block, then this console's own overrides of it
  for (const css of [lightBlock(yunui), app])
    for (const m of css.matchAll(/--chart-([123]):\s*(#[0-9a-f]{6})/g))
      colours[m[1]] = m[2];
  assert.deepEqual(Object.keys(colours).sort(), ["1", "2", "3"]);
  for (const [n, hex] of Object.entries(colours))
    assert.ok(1.05 / (luminance(hex) + 0.05) >= 3, `--chart-${n} ${hex}`);
});
