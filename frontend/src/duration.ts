import { number } from "./ui";

/** The one duration formatter: 1 s and above in seconds with one decimal, below that in whole ms. The space does not break. */
export const formatMs = (ms: number) =>
  ms >= 1000
    ? `${number(ms / 1000, 1)}\u00a0s`
    : `${number(ms, ms < 100 ? 1 : 0)}\u00a0ms`;
export const durationUnit = (ms: number) => (ms >= 1000 ? "s" : "ms");
export const durationValue = (ms: number) =>
  ms >= 1000 ? number(ms / 1000, 1) : number(ms, ms < 100 ? 1 : 0);
