import { pairText } from "./pair-text.ts";
import { has, t, tr, useLocale } from "./i18n/index.ts";
import type { Row } from "./RequestTrace";
import { specStory, type DepthStat } from "./speculation";
import { number, Readout } from "./ui";

const pct = (rate: number | null, digits = 0) =>
  rate == null ? "—" : `${number(rate * 100, digits)}%`;

/**
 * Acceptance per draft depth: one fixed-height column per depth, the fill is accepted / drafted.
 * The numbers sit under the columns, so the figure never depends on the bar alone.
 */
export function DepthBars({
  depths,
  testId = "spec-depth",
}: {
  depths: readonly DepthStat[];
  testId?: string;
}) {
  if (!depths.length) return null;
  return (
    <ul
      className="flex items-end gap-2 tabular-nums"
      data-testid={testId}
      aria-label={t("requests.spec.depthLabel")}
    >
      {depths.map((d) => (
        <li
          key={d.depth}
          className="flex min-w-0 max-w-14 flex-1 flex-col items-center gap-1"
          title={t("requests.spec.depthTip", {
            depth: d.depth,
            accepted: number(d.accepted, 0),
            drafted: number(d.drafted, 0),
          })}
        >
          <span className="text-xs">{pct(d.rate)}</span>
          <span
            aria-hidden="true"
            className="relative block h-10 w-full overflow-hidden rounded-sm bg-muted"
          >
            <span
              className="absolute inset-x-0 bottom-0 bg-primary"
              style={{ height: `${Math.round((d.rate ?? 0) * 100)}%` }}
            />
          </span>
          <span className="text-xs text-muted-foreground">
            {t("requests.spec.depthN", { depth: d.depth })}
          </span>
        </li>
      ))}
    </ul>
  );
}

/** One request's speculation: drafter, acceptance, tokens per round, per-depth acceptance, copy drafts. */
export function SpeculationDetail({
  row,
}: {
  row: Pick<Row, "speculative" | "reasons">;
}) {
  useLocale();
  const s = specStory(row);
  if (!s) return null;
  return (
    <section
      className="space-y-3 pt-1"
      data-testid="request-speculation"
      aria-label={t("requests.detail.speculative")}
    >
      <div className="grid grid-cols-2 gap-x-5 gap-y-2 sm:grid-cols-3">
        <Readout
          label={t("requests.detail.speculative")}
          value={s.mode ?? "—"}
        />
        <Readout
          label={t("requests.detail.acceptance")}
          value={s.acceptance == null ? "—" : number(s.acceptance * 100, 0)}
          unit={s.acceptance == null ? undefined : "%"}
          hint={
            s.drafted != null && s.accepted != null
              ? pairText(number(s.accepted, 0), number(s.drafted, 0))
              : undefined
          }
        />
        <Readout
          label={t("requests.detail.rounds")}
          value={number(s.rounds, 0)}
        />
        <Readout
          label={t("requests.spec.tokensPerRound")}
          value={s.tokensPerRound == null ? "—" : number(s.tokensPerRound, 2)}
          hint={t("requests.spec.tokensPerRoundHint")}
        />
        {s.blockSize != null && (
          <Readout
            label={t("requests.spec.blockSize")}
            value={number(s.blockSize, 0)}
            hint={t("requests.spec.blockSizeHint")}
          />
        )}
        {s.copy && (
          <Readout
            label={t("requests.spec.copyDrafts")}
            value={number(s.copy.rounds, 0)}
            unit={t("requests.spec.copyUnit")}
            hint={t("requests.spec.copyHint", {
              tokens: number(s.copy.tokens, 0),
            })}
          />
        )}
      </div>
      {s.depths.length > 0 ? (
        <div className="space-y-1.5">
          <p className="text-xs text-muted-foreground">
            {t("requests.spec.depthTitle")}
          </p>
          <DepthBars depths={s.depths} />
        </div>
      ) : (
        <p className="text-xs text-muted-foreground">
          {t("requests.spec.depthNone")}
        </p>
      )}
      {s.reason && (
        <p className="text-xs text-muted-foreground">
          {t("requests.spec.reason")}{" "}
          {/* i18n-keys: requests.spec.reasonName. */}
          {has(`requests.spec.reasonName.${s.reason}`)
            ? tr(`requests.spec.reasonName.${s.reason}`)
            : s.reason}
        </p>
      )}
    </section>
  );
}
