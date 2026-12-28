// YunUI falls back to its built-in English for a string the console does not translate, so a new one would appear in
// English in a Chinese console without any error. Every string it ships must be in all three dictionaries.
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";
import en from "../src/i18n/locales/en/yunui.ts";
import zhCN from "../src/i18n/locales/zh-CN/yunui.ts";
import zhTW from "../src/i18n/locales/zh-TW/yunui.ts";

const dist = new URL("../node_modules/@yuhuanowo/yunui/dist/", import.meta.url);

function builtIn(): string[] {
  for (const file of readdirSync(dist).filter((f) => f.endsWith(".js"))) {
    const code = readFileSync(new URL(file, dist), "utf8");
    const start = code.indexOf("var ENGLISH = {");
    if (start < 0) continue;
    const table = code.slice(start + 14, code.indexOf("\n};", start) + 2);
    const words = new Function(`return (${table})`)() as Record<string, object>;
    return Object.entries(words).flatMap(([space, keys]) =>
      Object.keys(keys).map((key) => `${space}.${key}`),
    );
  }
  return [];
}

test("every built-in string of YunUI is translated", () => {
  const keys = builtIn();
  assert.ok(keys.length > 80, `found ${keys.length} built-in strings`);
  for (const [locale, words] of Object.entries({
    en,
    "zh-CN": zhCN,
    "zh-TW": zhTW,
  }))
    assert.deepEqual(
      keys.filter((key) => !(key in words)),
      [],
      locale,
    );
});
