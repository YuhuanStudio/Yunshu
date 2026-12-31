import type { Harness } from "./api.ts";

/** Where an agent stands: can start, only its adapter is missing, or not on this Mac. */
export const standing = (h: Harness): "ready" | "adapter" | "absent" =>
  h.installed ? "ready" : h.needs ? "adapter" : "absent";

const RANK = { ready: 0, adapter: 1, absent: 2 };

export const byStanding = (list: readonly Harness[]): Harness[] =>
  [...list].sort((a, b) => RANK[standing(a)] - RANK[standing(b)]);

/** The agent to start on: the last one chosen, else the best placed one of the sorted list. */
export const firstPick = (sorted: readonly Harness[], last: string): string =>
  (sorted.find((h) => h.harness === last) ?? sorted[0])?.harness ?? "";
