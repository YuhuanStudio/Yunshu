import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@yuhuanowo/yunui";

/** queued / prefill / decode are a request's live phases; done / failed / cancelled its outcome; running is a download in progress. */
export type StatusTone =
  "queued" | "prefill" | "decode" | "running" | "done" | "failed" | "cancelled";
const TONE_TEXT: Record<StatusTone, string> = {
  queued: "text-muted-foreground",
  prefill: "text-(--warning)",
  decode: "text-(--success)",
  running: "text-(--info)",
  done: "text-(--success)",
  failed: "text-(--error)",
  cancelled: "text-muted-foreground",
};
/**
 * The form says what kind of state it is, so it never rests on the colour: a filled dot runs or ran, a ring is work
 * that can wait, two bars stand still (waiting for others or for memory), a dash was cancelled (the user's own
 * choice, so no outcome colour).
 */
export type StatusShape = "solid" | "ring" | "paused" | "dash";
const SHAPE: Record<StatusShape, string> = {
  solid: "size-2 rounded-full bg-current",
  ring: "size-2.5 rounded-full border-2 border-current",
  paused: "h-2 w-2 border-x-[3px] border-current",
  dash: "h-0.5 w-2.5 rounded-full bg-current",
};

/** A status as a small lamp: the word lives in aria-label and the tooltip, never in the cell. */
export function StatusDot({
  tone,
  label,
  shape = tone === "cancelled" ? "dash" : "solid",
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
            // one box for every form, so a change of form moves nothing
            className={`inline-flex size-2.5 shrink-0 items-center justify-center ${TONE_TEXT[tone]}`}
          >
            <span className={SHAPE[shape]} />
          </span>
        </TooltipTrigger>
        <TooltipContent>{label}</TooltipContent>
      </Tooltip>
    </TooltipProvider>
  );
}
