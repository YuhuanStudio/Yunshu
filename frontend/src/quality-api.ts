import { requestJsonAsCaller, type Connection } from "./api.ts";

export type QualityRow = {
  id: string;
  name?: string;
  status?: string;
  result_counts?: Record<string, number>;
  [key: string]: unknown;
};
export function parseQualityPage(value: unknown): {
  data: QualityRow[];
  next?: string;
} {
  if (!value || typeof value !== "object")
    throw new Error("Invalid evaluation list");
  const page = value as Record<string, unknown>;
  if (!Array.isArray(page.data) || typeof page.has_more !== "boolean")
    throw new Error("Invalid evaluation list");
  const data = page.data.filter(
    (row): row is QualityRow =>
      !!row && typeof row === "object" && typeof row.id === "string",
  );
  if (page.has_more && (typeof page.last_id !== "string" || !page.last_id))
    throw new Error("Missing page cursor");
  return { data, next: page.has_more ? (page.last_id as string) : undefined };
}
export async function listQuality(
  connection: Connection,
  path: string,
): Promise<QualityRow[]> {
  const rows: QualityRow[] = [],
    seen = new Set<string>();
  let after: string | undefined;
  do {
    const page = parseQualityPage(
      await requestJsonAsCaller(connection, path, {
        search: after ? { limit: "100", after } : { limit: "100" },
      }),
    );
    rows.push(...page.data);
    after = page.next;
    if (after && seen.has(after)) throw new Error("Repeated page cursor");
    if (after) seen.add(after);
  } while (after);
  return rows;
}
