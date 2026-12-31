import type { ReactNode } from "react";
import {
  TraceInspector,
  type FigureProps,
  type TraceSection,
  type TraceStatus,
} from "@yuhuanowo/yunui/patterns";
import { t, useLocale } from "./i18n/index.ts";
import { formatMs, formatSeconds, optionalMs } from "./duration";
import { number } from "./ui";
import { StageRail, type Row } from "./RequestTrace";
import { breakdown, timeline, timelineLabels } from "./RequestTimeline";
import {
  CacheRead,
  PrefillMeter,
  StreamPace,
  TokenTrace,
  TurnStages,
} from "./RequestTraceViews";
import { RequestWaterfall } from "./RequestWaterfall";
import { SpeculationDetail } from "./SpeculationDetail";
import { cacheStory } from "./request-story";
import { specStory } from "./speculation";

const percent = (rate: number | null | undefined) =>
  rate == null ? "—" : `${number(rate * 100, 0)}%`;

/** The numbers of a finished request: where the time went, the tokens, the speeds. */
function finishedFigures(row: Row): FigureProps[] {
  const b = breakdown(row),
    prompt = row.prompt_tokens ?? null,
    cached = row.cached_tokens ?? 0,
    spec = row.speculative;
  const ms = (v: number | null) => (v == null ? "—" : formatMs(v));
  return [
    { label: t("requests.breakdown.queue"), value: ms(b.queue) },
    { label: t("requests.breakdown.ttft"), value: ms(b.ttft) },
    { label: t("requests.breakdown.decode"), value: ms(b.decode) },
    { label: t("requests.breakdown.total"), value: ms(b.total) },
    {
      label: t("requests.breakdown.cachedTokens"),
      value: number(prompt == null ? null : cached, 0),
    },
    {
      label: t("requests.breakdown.newTokens"),
      value: number(prompt == null ? null : Math.max(prompt - cached, 0), 0),
    },
    {
      label: t("requests.breakdown.outputTokens"),
      value: number(row.completion_tokens, 0),
    },
    {
      label: t("requests.breakdown.specAccept"),
      value: percent(spec?.acceptance_rate),
      hint: spec ? undefined : t("requests.breakdown.specOff"),
    },
    {
      label: t("requests.detail.decode"),
      value: number(row.decode_tps),
      unit: "tok/s",
    },
    {
      label: t("requests.detail.prefill"),
      value: number(row.prefill_tps),
      unit: "tok/s",
    },
    // a transcription has no tokens: only what this kind of request has is shown
  ].filter((figure) => figure.value !== "—");
}

/** The numbers of a request still running (or one whose end was not seen). */
function liveFigures(row: Row): FigureProps[] {
  const queued: FigureProps[] =
    row.phase === "queued"
      ? [
          {
            label: t("requests.detail.queuePosition"),
            value: number(row.queue_position, 0),
          },
          {
            label: t("requests.detail.queueWait"),
            value: optionalMs(row.queue_est_wait_ms),
          },
        ]
      : [];
  return [
    ...queued,
    {
      label: t("requests.detail.elapsed"),
      value: formatSeconds(row.elapsed_s),
    },
    {
      label: t("requests.detail.inputTokens"),
      value: number(row.prompt_tokens, 0),
    },
    {
      label: t("requests.detail.cachedTokens"),
      value: number(row.cached_tokens, 0),
    },
    {
      label: t("requests.detail.outputTokens"),
      value: number(row.completion_tokens, 0),
    },
    { label: t("requests.detail.ttft"), value: optionalMs(row.ttft_ms) },
    {
      label: t("requests.detail.decode"),
      value: number(
        row.decode_tps ??
          (row.phase === "decode" ? row.tokens_per_second : null),
      ),
      unit: "tok/s",
    },
    {
      label: t("requests.detail.prefill"),
      value: number(
        row.prefill_tps ??
          (row.phase === "prefill" ? row.tokens_per_second : null),
      ),
      unit: "tok/s",
    },
  ];
}

/** One request, the same in the side column and the sheet: YunUI's TraceInspector over the engine's fields. */
export default function RequestDetail({
  row,
  gone,
  status,
  title,
  summary,
  actions,
  headingLevel,
}: {
  row: Row;
  /** Its end was not seen: no stage rail. */
  gone: boolean;
  status: TraceStatus;
  title: ReactNode;
  summary?: ReactNode;
  actions?: ReactNode;
  headingLevel?: 2 | 3;
}) {
  useLocale();
  const done = row.phase === "complete";
  const line = done ? timeline(row) : null;
  const sections: TraceSection[] = [];
  const add = (key: string, heading: string, content: ReactNode) =>
    sections.push({ key, title: heading, content, defaultOpen: true });
  if (!done && !gone)
    add(
      "live",
      t("requests.trace.stagesLabel"),
      <div className="space-y-3">
        <StageRail phase={row.phase} />
        <PrefillMeter row={row} />
      </div>,
    );
  add("tokens", t("requests.detail.tokens"), <TokenTrace row={row} />);
  if (cacheStory(row))
    add("cache", t("requests.detail.cache"), <CacheRead row={row} />);
  if (done) {
    add("pace", t("requests.detail.pace"), <StreamPace row={row} />);
    add("turn", t("requests.stage.title"), <TurnStages row={row} />);
    if (row.source === "ring" || row.source === "archive")
      add(
        "waterfall",
        t("requests.waterfall.title"),
        <RequestWaterfall row={row} />,
      );
  }
  if (specStory(row))
    add(
      "speculation",
      t("requests.detail.speculative"),
      <SpeculationDetail row={row} />,
    );
  return (
    <TraceInspector
      // the narrow label column of the timeline: styles.css
      className="request-trace"
      headingLevel={headingLevel}
      status={status}
      title={title}
      id={row.id}
      summary={summary}
      figures={done ? finishedFigures(row) : liveFigures(row)}
      spans={line?.spans}
      markers={line?.markers}
      tracks={
        line ? [{ id: "t", label: t("requests.timeline.track") }] : undefined
      }
      duration={line?.duration}
      formatTime={formatMs}
      sections={sections}
      actions={actions}
      labels={{
        timeline: t("requests.timeline.timeline"),
        spans: timelineLabels(),
      }}
    >
      {done && (
        <>
          {!line && (
            <p className="m-0 text-xs text-muted-foreground">
              {t("requests.timeline.none")}
            </p>
          )}
          <p className="m-0 text-xs text-muted-foreground">
            {t("requests.detail.timelineNote")}
          </p>
        </>
      )}
    </TraceInspector>
  );
}
