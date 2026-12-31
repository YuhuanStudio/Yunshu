import {
  StatusIndicator,
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@yuhuanowo/yunui";

/** queued / prefill / decode are a request's live phases; done / failed / cancelled its outcome; running is a download in progress. */
export type StatusTone =
  "queued" | "prefill" | "decode" | "running" | "done" | "failed" | "cancelled";
const STATUS = {
  queued: "neutral",
  prefill: "away",
  decode: "online",
  running: "neutral",
  done: "online",
  failed: "busy",
  cancelled: "neutral",
} as const;
/**
 * The form says what kind of state it is, so it never rests on the colour (YunUI StatusIndicator shapes): a full
 * dot runs or ran, a ring is work that can wait, two bars stand still (waiting for others or for memory), a dash
 * was cancelled (the user's own choice, so no outcome colour).
 */
export type StatusShape = "dot" | "ring" | "paused" | "dash";

/** A status as a small lamp: the word lives in aria-label and the tooltip, never in the cell. */
export function StatusDot({
  tone,
  label,
  shape = tone === "cancelled" ? "dash" : "dot",
}: {
  tone: StatusTone;
  label: string;
  shape?: StatusShape;
}) {
  return (
    <TooltipProvider delayDuration={200}>
      <Tooltip>
        <TooltipTrigger asChild>
          <span
            role="img"
            aria-label={label}
            tabIndex={0}
            data-shape={shape}
            className="inline-flex shrink-0"
          >
            <StatusIndicator
              // a download in progress is information, not a state of health
              status={tone === "running" ? "info" : STATUS[tone]}
              shape={shape}
            />
          </span>
        </TooltipTrigger>
        <TooltipContent>{label}</TooltipContent>
      </Tooltip>
    </TooltipProvider>
  );
}
