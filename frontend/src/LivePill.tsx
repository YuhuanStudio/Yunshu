import { HeldText } from "@yuhuanowo/yunui";
import { StatusPill } from "@yuhuanowo/yunui/patterns";
import type { EngineStatus } from "./api";
import { livePill } from "./engineView";
import type { EngineConnectionPhase } from "./useEngine";
import type { OutageView } from "./outage-view";

/** The live pill's tone in StatusPill's names. */
export const pillTone = (tone: ReturnType<typeof livePill>["tone"]) =>
  tone === "online"
    ? "success"
    : tone === "away"
      ? "warning"
      : tone === "error"
        ? "danger"
        : "neutral";

/**
 * The always-visible live pill (top bar, every page): the connection when it is
 * not online, otherwise the engine phase with its own number (each number holds its own width,
 * see HeldText; the pill is otherwise as wide as its text). It never shows a
 * bare tok/s that is not live. Its text is not a live region: the phase is
 * spoken only when the user reaches it.
 */
export function LivePill({
  phase,
  status,
  outage,
}: {
  phase: EngineConnectionPhase;
  status: EngineStatus | null;
  outage?: OutageView["kind"];
}) {
  const pill = livePill(phase, status, outage);
  return (
    <StatusPill
      asChild
      tone={pillTone(pill.tone)}
      label={pill.phase}
      value={
        pill.detail ? (
          <span className="hidden xl:inline">
            <HeldText text={pill.detail} />
          </span>
        ) : undefined
      }
    >
      <span
        className="card bar-pill px-3 text-xs"
        data-testid="live-phase"
        data-phase={pill.phase}
      />
    </StatusPill>
  );
}
