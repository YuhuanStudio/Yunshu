import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@yuhuanowo/yunui";

/** queued / prefill / decode are a request's live phases; done / failed / cancelled its outcome; running is a download in progress. */
export type StatusTone =
  | "queued"
  | "prefill"
  | "decode"
  | "running"
  | "done"
  | "failed"
  | "cancelled";
const TONE_DOT: Record<StatusTone, string> = {
  queued: "bg-muted-foreground",
  prefill: "bg-(--warning)",
  decode: "bg-(--success)",
  running: "bg-(--info)",
  done: "bg-(--success)",
  failed: "bg-(--error)",
  // A ring, not a fill: a cancel is the user's own choice, so it reads as absent rather than as an outcome.
  cancelled: "border border-muted-foreground bg-transparent",
};

/** A status as a coloured dot: the word lives in aria-label and the tooltip, never in the cell. */
export function StatusDot({
  tone,
  label,
}: {
  tone: StatusTone;
  label: string;
}) {
  return (
    <TooltipProvider delayDuration={200}>
      <Tooltip>
        <TooltipTrigger asChild>
          <span
            role="img"
            aria-label={label}
            tabIndex={0}
            className={`inline-block size-2 shrink-0 rounded-full ${TONE_DOT[tone]}`}
          />
        </TooltipTrigger>
        <TooltipContent>{label}</TooltipContent>
      </Tooltip>
    </TooltipProvider>
  );
}
