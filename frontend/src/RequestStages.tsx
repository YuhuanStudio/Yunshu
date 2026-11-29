import type { Row } from "./RequestTrace";
import { RequestBreakdown, RequestTimeline } from "./RequestTimeline";
import { RequestWaterfall } from "./RequestWaterfall";

/** The finished-request stages block of the inspector: breakdown, timeline, waterfall (one lazy chunk). */
export default function RequestStages({ row }: { row: Row }) {
  return (
    <>
      <RequestBreakdown row={row} />
      <RequestTimeline row={row} />
      <RequestWaterfall row={row} />
    </>
  );
}
