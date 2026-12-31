import { Figure, FigureGrid } from "@yuhuanowo/yunui/patterns";
import { BarChart } from "@yuhuanowo/yunui";
import { pairText } from "./pair-text.ts";
import { has, t, tr, useLocale } from "./i18n/index.ts";
import type { Row } from "./RequestTrace";
import { specStory, type DepthStat } from "./speculation";
import { number } from "./ui";

const pct = (rate: number | null, digits = 0) =>
  rate == null ? "—" : `${number(rate * 100, digits)}%`;

/**
 * Acceptance per draft depth, accepted / drafted in percent.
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
    <div
      data-testid={testId}
      data-depths={depths.length}
      title={depths
        .map((d) =>
          t("requests.spec.depthTip", {
            depth: d.depth,
            accepted: number(d.accepted, 0),
            drafted: number(d.drafted, 0),
          }),
        )
        .join("\n")}
    >
      <BarChart
        density="compact"
        height={88}
        ariaLabel={t("requests.spec.depthLabel")}
        formatValue={(v) => `${number(v, 0)}%`}
        data={depths.map((d) => ({
          id: String(d.depth),
          label: t("requests.spec.depthN", { depth: d.depth }),
          value: d.rate == null ? null : d.rate * 100,
        }))}
      />
    </div>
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
      <FigureGrid max={3}>
        <Figure
          label={t("requests.detail.speculative")}
          value={s.mode ?? "—"}
        />
        <Figure
          label={t("requests.detail.acceptance")}
          value={s.acceptance == null ? "—" : number(s.acceptance * 100, 0)}
          unit={s.acceptance == null ? undefined : "%"}
          hint={
            s.drafted != null && s.accepted != null
              ? pairText(number(s.accepted, 0), number(s.drafted, 0))
              : undefined
          }
        />
        <Figure
          label={t("requests.detail.rounds")}
          value={number(s.rounds, 0)}
        />
        <Figure
          label={t("requests.spec.tokensPerRound")}
          value={s.tokensPerRound == null ? "—" : number(s.tokensPerRound, 2)}
          hint={t("requests.spec.tokensPerRoundHint")}
        />
        {s.blockSize != null && (
          <Figure
            label={t("requests.spec.blockSize")}
            value={number(s.blockSize, 0)}
            hint={t("requests.spec.blockSizeHint")}
          />
        )}
        {s.copy && (
          <Figure
            label={t("requests.spec.copyDrafts")}
            value={number(s.copy.rounds, 0)}
            unit={t("requests.spec.copyUnit")}
            hint={t("requests.spec.copyHint", {
              tokens: number(s.copy.tokens, 0),
            })}
          />
        )}
      </FigureGrid>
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
