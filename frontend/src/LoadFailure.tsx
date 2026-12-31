import { StateMessage } from "@yuhuanowo/yunui";
import { detailsLabels } from "./copy-labels.ts";
import { loadFailure } from "./load-failure.ts";

/** Why a model did not load: one sentence, and the engine's own words for who wants them. */
export function LoadFailure({ raw }: { raw: string }) {
  return (
    <StateMessage
      data-testid="load-failure"
      size="line"
      status="error"
      role="status"
      className="mx-0 justify-start text-start"
      title={loadFailure(raw)}
      details={raw}
      detailsLabels={detailsLabels()}
    />
  );
}
