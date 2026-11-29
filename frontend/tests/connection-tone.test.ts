import assert from "node:assert/strict";
import test from "node:test";
import { connectionTone, indicatorStatus } from "../src/connection-tone.ts";
import { livePill, liveDot } from "../src/engineView.ts";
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
    // the top-bar pill's dot is that tone
    assert.equal(
      liveDot(livePill(phase, null, outage).tone),
      indicatorStatus(tone),
      `pill ${phase}/${outage}`,
    );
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
