import type { CompletionUsage } from "./stream";
import { t } from "./i18n/index.ts";
import { number } from "./i18n/format.ts";

/** YunUI's context meter and usage dialog, from the usage the engine reports and the model's context length. */
export function usageOf(
  replies: readonly (CompletionUsage | undefined)[],
  limit: number | null | undefined,
) {
  const known = replies.filter((u): u is CompletionUsage => !!u);
  const last = known[known.length - 1];
  const prompt = last?.promptTokens ?? 0;
  const cached = Math.min(last?.cachedTokens ?? 0, prompt);
  const output = last?.completionTokens ?? 0;
  const segments = [
    { id: "cached", label: t("playground.stat.cached"), tokens: cached },
    {
      id: "input",
      label: t("playground.usage.input"),
      tokens: prompt - cached,
    },
    { id: "output", label: t("playground.usage.output"), tokens: output },
  ].filter((s) => s.tokens > 0);
  const sum = (pick: (u: CompletionUsage) => number | undefined) =>
    known.reduce((n, u) => n + (pick(u) ?? 0), 0);
  return {
    used: prompt + output,
    context: {
      used: prompt + output,
      limit: limit ?? undefined,
      segments,
    },
    totals: {
      input: sum((u) => u.promptTokens),
      output: sum((u) => u.completionTokens),
      cacheRead: sum((u) => u.cachedTokens),
    },
  };
}

export const usageLabels = () => ({
  context: t("playground.usage.context"),
  title: t("playground.usage.title"),
  close: t("playground.params.close"),
  details: t("playground.usage.details"),
  unknownLimit: t("playground.usage.unknownLimit"),
  freeSpace: t("playground.usage.free"),
  tokens: t("playground.usage.tokens"),
  input: t("playground.usage.input"),
  output: t("playground.usage.output"),
  cacheRead: t("playground.stat.cached"),
  total: t("playground.usage.total"),
  models: t("playground.usage.models"),
  fromCache: (percent: string) => t("playground.usage.fromCache", { percent }),
  calls: (n: number) => t("playground.usage.calls", { n }),
  modelTokens: (n: number) =>
    t("playground.usage.modelTokens", { n: number(n, 0) }),
  of: (used: string, limit: string) =>
    t("playground.usage.of", { used, limit }),
  left: (tokens: string) => t("playground.usage.left", { tokens }),
  contextUsed: (percent: string) => t("playground.usage.used", { percent }),
});
export const formatTokens = (n: number) => number(n, 0);
