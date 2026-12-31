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
      // the shell's top bar gives it its capsule
      flat
      tone={pillTone(pill.tone)}
      label={pill.phase}
      value={
        pill.detail ? (
          // the first figure alone, and only where a long title leaves it whole: the bar cut the rest off mid-word
          <span className="hidden whitespace-nowrap min-[1440px]:inline">
            <HeldText text={pill.detail.split(" · ")[0]!} />
          </span>
        ) : undefined
      }
    >
      <span data-testid="live-phase" data-phase={pill.phase} />
    </StatusPill>
  );
}
