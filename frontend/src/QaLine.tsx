import { SparklineTip } from "@yuhuanowo/yunui/charts";

/**
 * One QA series as YunUI's SparklineTip: the pointer (or arrow keys) reads each run's label and value, and the
 * range is printed above and below. A single run has no line to draw, so it is printed as text.
 */
export default function QaLine({
  values,
  labels,
  ariaLabel,
  format,
}: {
  values: number[];
  labels: string[];
  ariaLabel: string;
  format: (n: number) => string;
}) {
  if (values.length === 0) return null;
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  return (
    <div data-testid="qa-line" className="flex flex-col gap-1">
      <div className="flex justify-between text-xs tabular-nums text-muted-foreground">
        <span>{format(hi)}</span>
        {values.length === 1 && <span>{labels[0]}</span>}
      </div>
      {values.length > 1 ? (
        <SparklineTip
          data={values}
          min={lo}
          max={hi}
          width={640}
          height={160}
          area
          label={ariaLabel}
          readout={(v, i) => `${labels[i] ?? ""} · ${format(v)}`}
          className="h-40 w-full"
        />
      ) : (
        <p className="m-0 text-sm" role="img" aria-label={ariaLabel}>
          {format(values[0])}
        </p>
      )}
      <div className="text-xs tabular-nums text-muted-foreground">
        {format(lo)}
      </div>
    </div>
  );
}
