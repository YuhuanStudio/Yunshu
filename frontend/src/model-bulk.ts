import { runsAlone, type Model } from "./ui";
import { COMPARE_MAX } from "./model-library";

/** What can be done with a choice of models: each action takes only the ones it makes sense for. */
export interface BulkPlan {
  load: Model[];
  unload: Model[];
  /** Not the ones in memory: they are unloaded first, on purpose. */
  remove: Model[];
  /** Two to four stand side by side. */
  compare: boolean;
  /** GB the ones to load need on top of what is free; 0 when they fit or nothing is known. */
  shortGb: number;
}

export function bulkPlan(
  chosen: readonly Model[],
  freeGb: number | null | undefined,
  /** The engine deletes only what is in its own models folder. */
  deletable: (id: string) => boolean,
): BulkPlan {
  const load = chosen.filter(
    (m) => !m.loaded && !m.loading && !m.disk?.problem && runsAlone(m),
  );
  const need = load.reduce((n, m) => n + (m.size_gb ?? 0), 0);
  return {
    load,
    unload: chosen.filter((m) => m.loaded && !m.loading && !m.pinned),
    remove: chosen.filter(
      (m) => !m.loaded && !m.loading && !m.pinned && deletable(m.id),
    ),
    compare: chosen.length >= 2 && chosen.length <= COMPARE_MAX,
    shortGb: freeGb == null ? 0 : Math.max(0, need - freeGb),
  };
}

/** One after another; the ones that fail do not stop the rest. */
export async function eachOf(
  models: readonly Model[],
  act: (m: Model) => Promise<unknown>,
): Promise<{ id: string; why: string }[]> {
  const failed: { id: string; why: string }[] = [];
  for (const m of models)
    try {
      await act(m);
    } catch (e) {
      failed.push({
        id: m.id,
        why: e instanceof Error ? e.message : String(e),
      });
    }
  return failed;
}
