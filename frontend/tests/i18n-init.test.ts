import assert from "node:assert/strict";
import test from "node:test";
import {
  getLocale,
  initI18n,
  loadLogsMessages,
  setLocale,
  t,
} from "../src/i18n/index.ts";
import en from "../src/i18n/locales/en/logs.ts";

test("a page opened by its address shows its texts in the detected language", async () => {
  await loadLogsMessages(); // the route loads before the language is known
  localStorageStub("en");
  await initI18n();
  assert.equal(getLocale(), "en");
  const plain = Object.entries(en as Record<string, unknown>).filter(
    ([, v]) => typeof v === "string" && !(v as string).includes("{"),
  );
  assert.ok(plain.length > 5);
  for (const [key, value] of plain)
    assert.equal(t(`logs.${key}` as never), value);
  await setLocale("zh-TW");
});

function localStorageStub(locale: string) {
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: { getItem: () => locale, setItem: () => {}, removeItem: () => {} },
  });
}
