import { Details } from "./Details";
import { t } from "./i18n/index.ts";
import { loadFailure } from "./load-failure.ts";

/** Why a model did not load: one sentence, and the engine's own words for who wants them. */
export function LoadFailure({ raw }: { raw: string }) {
  return (
    <div data-testid="load-failure">
      <p className="text-xs text-error">{loadFailure(raw)}</p>
      <Details label={t("common.details")}>
        <p className="mt-1 [overflow-wrap:anywhere]">{raw}</p>
      </Details>
    </div>
  );
}
