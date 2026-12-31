/**
 * The engine's refusals in the person's words. It names what it refused (`param`, a part's type, a code) and says the
 * limit in English; anything not known here keeps the general sentence, with the engine's own text in the details.
 */
import { t } from "./i18n/index.ts";

const FIELDS: Record<string, () => string> = {
  temperature: () => t("errors.field.temperature"),
  top_p: () => t("errors.field.topP"),
  top_k: () => t("errors.field.topK"),
  min_p: () => t("errors.field.minP"),
  max_tokens: () => t("errors.field.maxTokens"),
  max_completion_tokens: () => t("errors.field.maxTokens"),
  repetition_penalty: () => t("errors.field.repetitionPenalty"),
};
const BOUND = /Input should be (greater|less) than(?: or equal to)? (-?[\d.]+)/;

export function refusalWords(error: unknown): string | null {
  const e = error as { code?: unknown; param?: unknown; message?: unknown };
  if (!e || typeof e.message !== "string") return null;
  if (e.code === "memory_oom") return t("errors.refused.memory");
  const part = /invalid content part type '([^']{1,60})'/.exec(e.message);
  if (part) return t("errors.refused.part", { type: part[1]! });
  if (e.code !== "validation_error" || typeof e.param !== "string") return null;
  const field = FIELDS[e.param]?.() ?? e.param;
  const bound = BOUND.exec(e.message);
  if (!bound) return t("errors.refused.value", { field });
  return bound[1] === "greater"
    ? t("errors.refused.atLeast", { field, n: bound[2]! })
    : t("errors.refused.atMost", { field, n: bound[2]! });
}
