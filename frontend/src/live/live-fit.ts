/**
 * The engine's dry run of the load-time memory check (`/v1/yunshu/models/{id}/fit`). Asked for here directly: the
 * models pages' client is their own, and sharing it would split it out of their first load.
 */
import { requestJson, type Connection } from "../api";

export interface Fit {
  verdict: "fits" | "tight" | "wont_fit";
  wouldEvict: string[];
}

/** An engine that cannot say is taken to have room: the load itself still answers. */
export async function fitOf(connection: Connection, id: string): Promise<Fit> {
  try {
    const raw = await requestJson<{
      verdict?: string;
      would_evict?: unknown;
    }>(connection, `/yunshu/models/${encodeURIComponent(id)}/fit`);
    return {
      verdict:
        raw.verdict === "wont_fit" || raw.verdict === "tight"
          ? raw.verdict
          : "fits",
      wouldEvict: Array.isArray(raw.would_evict)
        ? raw.would_evict.filter((x): x is string => typeof x === "string")
        : [],
    };
  } catch {
    return { verdict: "fits", wouldEvict: [] };
  }
}
