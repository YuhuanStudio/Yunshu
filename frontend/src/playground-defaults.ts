import { parseSettings, type Thinking } from "./playground-library.ts";
import type { Sampling } from "./playground-sampling.ts";

/** What a model starts with in the Playground, kept in this browser per service address. */
export type ModelDefault = {
  temperature: number;
  maxTokens: number | null;
  sampling?: Sampling;
  thinking: Thinking;
};

const key = (baseUrl: string) =>
  `yunshu.console.playground.defaults:${baseUrl}`;

function all(baseUrl: string): Record<string, unknown> {
  try {
    const v = JSON.parse(localStorage.getItem(key(baseUrl)) ?? "{}");
    return v && typeof v === "object" && !Array.isArray(v) ? v : {};
  } catch {
    return {};
  }
}

export function readDefault(
  baseUrl: string,
  model: string,
): ModelDefault | null {
  const stored = all(baseUrl);
  if (!Object.hasOwn(stored, model)) return null;
  const p = parseSettings(stored[model]);
  return p
    ? {
        temperature: p.temperature,
        maxTokens: p.maxTokens,
        ...(p.sampling ? { sampling: p.sampling } : {}),
        thinking: p.thinking,
      }
    : null;
}

/** `null` forgets the model's default. Returns false when the browser will not keep it. */
export function writeDefault(
  baseUrl: string,
  model: string,
  value: ModelDefault | null,
): boolean {
  const { [model]: _, ...rest } = all(baseUrl);
  try {
    localStorage.setItem(
      key(baseUrl),
      JSON.stringify(value ? { ...rest, [model]: value } : rest),
    );
    return true;
  } catch {
    return false;
  }
}

/** Every saved default, checked, for the exported file. */
export function allDefaults(baseUrl: string): Record<string, ModelDefault> {
  return Object.fromEntries(
    Object.keys(all(baseUrl)).flatMap((model) => {
      const d = readDefault(baseUrl, model);
      return d ? [[model, d]] : [];
    }),
  );
}

/** Defaults from an imported file; one already set here stays. */
export function mergeDefaults(baseUrl: string, data: unknown): void {
  if (!data || typeof data !== "object" || Array.isArray(data)) return;
  for (const [model, raw] of Object.entries(data)) {
    const p = parseSettings(raw);
    if (p && !readDefault(baseUrl, model))
      writeDefault(baseUrl, model, {
        temperature: p.temperature,
        maxTokens: p.maxTokens,
        ...(p.sampling ? { sampling: p.sampling } : {}),
        thinking: p.thinking,
      });
  }
}
