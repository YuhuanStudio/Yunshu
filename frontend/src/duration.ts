import { number } from "./ui";

/**
 * The one duration formatter: below 1 s in whole ms, below a minute in seconds with one decimal, above that in the two
 * largest units ("2m 5s", "1h 6m"), so every value fits a column. The spaces do not break.
 */
export const formatMs = (ms: number): string => {
  if (ms >= 3_600_000) {
    const m = Math.floor(ms / 60_000);
    return `${Math.floor(m / 60)}h\u00a0${m % 60}m`;
  }
  if (ms >= 60_000) {
    const s = Math.floor(ms / 1000);
    return `${Math.floor(s / 60)}m\u00a0${s % 60}s`;
  }
  return ms >= 1000
    ? `${number(ms / 1000, 1)}\u00a0s`
    : `${number(ms, ms < 100 ? 1 : 0)}\u00a0ms`;
};
/** A live age the engine gives in seconds. */
export const formatSeconds = (s: number | null | undefined) =>
  s == null ? "—" : formatMs(s * 1000);
export const optionalMs = (ms: number | null | undefined) =>
  ms == null ? "—" : formatMs(ms);
export const durationUnit = (ms: number) => (ms >= 1000 ? "s" : "ms");
export const durationValue = (ms: number) =>
  ms >= 1000 ? number(ms / 1000, 1) : number(ms, ms < 100 ? 1 : 0);
