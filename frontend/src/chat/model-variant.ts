/** What tells two checkpoints with the same display name apart (12-15: "d1-3B" and "d1-3B-MLX-8bit" both read "d1 3B"):
 *  the quantization in the id ("8-bit", "4-bit", "oQ4e", "bf16"), else the id itself. */
export function variantOf(id: string): string {
  const bits = /(\d+)[-_]?bit/i.exec(id);
  if (bits) return `${bits[1]}-bit`;
  const tag = /\b(oQ[\d.]+e?|bf16|fp16|fp8|mxfp4|q\d)\b/i.exec(
    id.replace(/[-_]/g, " "),
  );
  return tag ? tag[1] : id;
}

/** Ids whose display label another row shares. */
export function twinIds(
  rows: readonly { id: string; label: string }[],
): Set<string> {
  const seen = new Map<string, number>();
  for (const r of rows) seen.set(r.label, (seen.get(r.label) ?? 0) + 1);
  return new Set(
    rows.filter((r) => (seen.get(r.label) ?? 0) > 1).map((r) => r.id),
  );
}
