import { number } from "./ui";

/** The one duration formatter: 1 s and above in seconds with one decimal, below that in whole ms. */
export const formatMs = (ms: number) =>
  ms >= 1000
    ? `${number(ms / 1000, 1)} s`
    : `${number(ms, ms < 100 ? 1 : 0)} ms`;
export const durationUnit = (ms: number) => (ms >= 1000 ? "s" : "ms");
export const durationValue = (ms: number) =>
  ms >= 1000 ? number(ms / 1000, 1) : number(ms, ms < 100 ? 1 : 0);
