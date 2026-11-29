import type { OutageView } from "./outage-view.ts";

export type StateTone = "neutral" | "warning" | "danger";

/**
 * The one colour of a connection / engine state that is not online, for every surface that shows it (top-bar pill, status band
 * capsule, alert capsule): connecting is neutral, a refused token or a routine pause / restart / switch is amber, an engine that is
 * simply not there (offline, no engine at all) is red.
 */
export function connectionTone(
  phase: "connecting" | "online" | "offline" | "unauthorized",
  outage: OutageView["kind"] = "none",
): StateTone {
  if (phase === "connecting") return "neutral";
  if (phase === "unauthorized") return "warning";
  if (
    phase === "offline" &&
    (outage === "restarting" || outage === "switching" || outage === "paused")
  )
    return "warning";
  return "danger";
}

/** YunUI's StatusIndicator has no tone names: amber is "away", red is "busy". */
export function indicatorStatus(tone: StateTone): "neutral" | "away" | "busy" {
  return tone === "neutral" ? "neutral" : tone === "warning" ? "away" : "busy";
}
