import { lazyPart } from "./lazy-page";
import { Suspense } from "react";
import { Sparkline } from "@yuhuanowo/yunui";
import type { SparklineTipProps } from "@yuhuanowo/yunui/charts";

// Apart from AnalyticsPanels so a page that only draws sparklines does not load the chart cards.
const ConsoleSparkTip = lazyPart(() => import("./charts/SparkTip"));

/** A sparkline that reads out the sample under the pointer; a plain sparkline until the chart chunk arrives. */
export function SparkTip(props: SparklineTipProps) {
  const { readout, ...plain } = props;
  void readout;
  return (
    <Suspense fallback={<Sparkline {...plain} />}>
      <ConsoleSparkTip {...props} />
    </Suspense>
  );
}
