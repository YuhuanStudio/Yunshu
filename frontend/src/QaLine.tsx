import { linePath } from "./admin-qa-api";

const W = 640;
const H = 160;

/**
 * A small line chart drawn as inline SVG (no charting dependency): one series, a dot per value with its label as the
 * hover title, and the range printed at the top and bottom. The colour is the text colour of the surrounding card.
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
  const g = linePath(values, W, H);
  return (
    <svg
      role="img"
      aria-label={ariaLabel}
      viewBox={`0 0 ${W} ${H}`}
      className="h-40 w-full text-primary"
      data-testid="qa-line"
    >
      <line
        x1={0}
        x2={W}
        y1={H - 1}
        y2={H - 1}
        stroke="currentColor"
        strokeOpacity={0.2}
      />
      {g.d && (
        <path
          d={g.d}
          fill="none"
          stroke="currentColor"
          strokeWidth={2}
          vectorEffect="non-scaling-stroke"
        />
      )}
      {g.xy.map(([x, y], i) => (
        <circle key={i} cx={x} cy={y} r={3.5} fill="currentColor">
          <title>{labels[i] ?? ""}</title>
        </circle>
      ))}
      {values.length > 0 && (
        <>
          <text x={4} y={12} fontSize={11} fill="currentColor" opacity={0.7}>
            {format(g.max)}
          </text>
          <text x={4} y={H - 4} fontSize={11} fill="currentColor" opacity={0.7}>
            {format(g.min)}
          </text>
        </>
      )}
    </svg>
  );
}
