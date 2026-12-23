import assert from "node:assert/strict";
import test from "node:test";
import { clock, dateTime, requestTime } from "../src/i18n/format.ts";

test("request times include the date outside the current local day", () => {
  const today = new Date(2026, 11, 23, 12).getTime();
  const yesterday = new Date(2026, 11, 22, 12).getTime();
  assert.equal(requestTime(today, today), clock(today));
  assert.equal(requestTime(yesterday, today), dateTime(yesterday));
});
