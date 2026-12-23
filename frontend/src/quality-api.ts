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

/** Field paths that can be checked without contacting the server. */
export function qualityFileErrors(
  obj: Record<string, unknown>,
  run: boolean,
): string[] {
  const errors: string[] = [];
  const object = (v: unknown): v is Record<string, unknown> =>
    !!v && typeof v === "object" && !Array.isArray(v);
  if (obj.name !== undefined && typeof obj.name !== "string")
    errors.push("name");
  if (run) {
    const ds = obj.data_source;
    if (!object(ds)) errors.push("data_source");
    else {
      if (!["jsonl", "completions"].includes(String(ds.type)))
        errors.push("data_source.type");
      if (!object(ds.source)) errors.push("data_source.source");
      else if (
        !["file_id", "file_content", "stored_completions"].includes(
          String(ds.source.type),
        )
      )
        errors.push("data_source.source.type");
      else if (
        ds.source.type === "file_content" &&
        !Array.isArray(ds.source.content)
      )
        errors.push("data_source.source.content");
      else if (ds.source.type === "file_id" && typeof ds.source.id !== "string")
        errors.push("data_source.source.id");
      if (ds.type === "completions" && ds.model && !object(ds.input_messages))
        errors.push("data_source.input_messages");
    }
  } else {
    const config = obj.data_source_config;
    if (!object(config)) errors.push("data_source_config");
    else {
      if (
        !["custom", "logs", "stored_completions"].includes(String(config.type))
      )
        errors.push("data_source_config.type");
      if (config.type === "custom" && !object(config.item_schema))
        errors.push("data_source_config.item_schema");
    }
    if (!Array.isArray(obj.testing_criteria) || !obj.testing_criteria.length)
      errors.push("testing_criteria");
    else
      obj.testing_criteria.forEach((criterion, i) => {
        if (
          !object(criterion) ||
          typeof criterion.name !== "string" ||
          !criterion.name
        )
          errors.push(`testing_criteria[${i}].name`);
        if (
          !object(criterion) ||
          ![
            "string_check",
            "text_similarity",
            "score_model",
            "label_model",
            "yunshu.answer_match",
          ].includes(String(criterion.type))
        )
          errors.push(`testing_criteria[${i}].type`);
      });
  }
  return errors;
}
