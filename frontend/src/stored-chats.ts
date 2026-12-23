import { requestJsonAsCaller, type Connection } from "./api.ts";
import type { HistoryEntry, HistoryMessage } from "./playground-library.ts";
import { parseQualityPage } from "./quality-api.ts";

export async function storedList(connection: Connection, path: string) {
  const rows: Record<string, unknown>[] = [],
    seen = new Set<string>();
  let after: string | undefined;
  do {
    const page = parseQualityPage(
      await requestJsonAsCaller(connection, path, {
        search: { limit: "100", ...(after ? { after } : {}) },
      }),
    );
    rows.push(...page.data);
    after = page.next;
    if (after && seen.has(after)) throw new Error("Repeated page cursor");
    if (after) seen.add(after);
  } while (after);
  return rows;
}

export function storedEntry(
  completion: Record<string, unknown>,
  input: Record<string, unknown>[],
): HistoryEntry {
  const choices = completion.choices;
  const answer =
    Array.isArray(choices) && choices[0] && typeof choices[0] === "object"
      ? choices[0].message
      : undefined;
  const all = [...input, answer];
  const messages: HistoryMessage[] = [];
  let system = "";
  for (const value of all) {
    if (!value || typeof value !== "object")
      throw new Error("Unsupported stored message");
    const m = value as Record<string, unknown>;
    if (
      typeof m.content !== "string" ||
      !["user", "assistant", "system"].includes(String(m.role)) ||
      m.tool_calls ||
      (Array.isArray(m.content_parts) &&
        m.content_parts.some((p: { type?: string }) => p.type !== "text"))
    )
      throw new Error("Unsupported stored message");
    if (m.role === "system") {
      system += (system ? "\n" : "") + m.content;
      continue;
    }
    messages.push({ role: m.role as "user" | "assistant", content: m.content });
  }
  if (typeof completion.id !== "string")
    throw new Error("Invalid stored completion");
  return {
    id: `server-${completion.id}-${Date.now()}`,
    title: messages[0]?.content.slice(0, 80) || completion.id,
    at: Date.now(),
    model: typeof completion.model === "string" ? completion.model : "",
    messages,
    settings: {
      system,
      temperature: 1,
      maxTokens: 1024,
      thinking: "auto",
      format: "text",
    },
  };
}
