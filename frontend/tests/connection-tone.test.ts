import assert from "node:assert/strict";
import test from "node:test";
import { connectionTone } from "../src/connection-tone.ts";
import { footerPills } from "../src/footer-status.ts";

const cases = [
  ["connecting", "none", "neutral"],
  ["unauthorized", "none", "warning"],
  ["offline", "restarting", "warning"],
  ["offline", "paused", "warning"],
  ["offline", "switching", "warning"],
  ["offline", "down", "danger"],
  ["offline", "none", "danger"],
] as const;

test("one tone per connection state, the same on the top-bar pill, the band and the alert capsule", () => {
  for (const [phase, outage, tone] of cases) {
    assert.equal(connectionTone(phase, outage), tone, `${phase}/${outage}`);
    // so is the band's engine capsule
    const calm =
      outage === "restarting" || outage === "paused" || outage === "switching"
        ? outage
        : undefined;
    const pill = footerPills({
      phase,
      errorStatus: null,
      status: null,
      gpuBusy: null,
      ledger: null,
      calm,
    })[0];
    assert.equal(pill.tone, tone, `band ${phase}/${outage}`);
  }
});
