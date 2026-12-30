import { localStore } from "../local-store.ts";
import { listOf } from "./shared";

export type Kind = "gateway" | "cloud" | "self";
export type Format = "chat" | "responses" | "anthropic";
export interface Service {
  id: string;
  /** The maker's own name, the same in every language; empty for "other compatible service". */
  name: string;
  kind: Kind;
  url: string;
  format: Format;
  keyPage?: string;
}

const s = (
  id: string,
  name: string,
  url: string,
  extra: Partial<Service> = {},
): Service => ({ id, name, url, kind: "cloud", format: "chat", ...extra });
const self = { kind: "self" as const };

export const SERVICES: Service[] = [
  s("yunxin", "Yunxin", "", { kind: "gateway" }),
  s("openai", "OpenAI", "https://api.openai.com/v1", {
    keyPage: "https://platform.openai.com/api-keys",
  }),
  s("anthropic", "Anthropic", "https://api.anthropic.com/v1", {
    format: "anthropic",
    keyPage: "https://console.anthropic.com/settings/keys",
  }),
  s(
    "google",
    "Google Gemini",
    "https://generativelanguage.googleapis.com/v1beta/openai",
    { keyPage: "https://aistudio.google.com/apikey" },
  ),
  s("openrouter", "OpenRouter", "https://openrouter.ai/api/v1", {
    keyPage: "https://openrouter.ai/keys",
  }),
  s("deepseek", "DeepSeek", "https://api.deepseek.com/v1", {
    keyPage: "https://platform.deepseek.com/api_keys",
  }),
  s("qwen", "Qwen", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
  s("xai", "xAI", "https://api.x.ai/v1"),
  s("mistral", "Mistral", "https://api.mistral.ai/v1"),
  s("groq", "Groq", "https://api.groq.com/openai/v1", {
    keyPage: "https://console.groq.com/keys",
  }),
  s("moonshot", "Moonshot", "https://api.moonshot.ai/v1"),
  s("zhipu", "Zhipu", "https://open.bigmodel.cn/api/paas/v4"),
  s("siliconflow", "SiliconFlow", "https://api.siliconflow.com/v1"),
  s("together", "Together AI", "https://api.together.xyz/v1"),
  s("ollama", "Ollama", "http://127.0.0.1:11434/v1", self),
  s("lmstudio", "LM Studio", "http://127.0.0.1:1234/v1", self),
  s("vllm", "vLLM", "http://127.0.0.1:8000/v1", self),
  s("llamacpp", "llama.cpp", "http://127.0.0.1:8080/v1", self),
  s("sglang", "SGLang", "http://127.0.0.1:30000/v1", self),
  s("custom", "", "", self),
];
export const serviceOf = (id: string) =>
  SERVICES.find((x) => x.id === id) ?? SERVICES[SERVICES.length - 1]!;

export interface ProviderModel {
  id: string;
  on: boolean;
  caps: string[];
  /** The context window the person says it has. */
  context?: number;
}
/** A service the user keeps in the list: a name and an address. Never a key. */
export interface Provider {
  key: string;
  service: string;
  name: string;
  url: string;
  format: string;
  models: ProviderModel[];
}

const seed = (id: string): Provider => {
  const x = serviceOf(id);
  return {
    key: id,
    service: id,
    name: x.name,
    url: x.url,
    format: x.format,
    models: [],
  };
};
const isProviders = listOf<Provider>("key", "service", "name", "url", "format");
export const providers = localStore<Provider[]>(
  "yunshu.console.cloudProviders",
  [
    "yunxin",
    "openai",
    "anthropic",
    "google",
    "openrouter",
    "ollama",
    "lmstudio",
  ].map(seed),
  (v): v is Provider[] =>
    isProviders(v) && v.every((p) => Array.isArray(p.models)),
);

/** An address fit to be kept: http(s), and nothing in it that could carry a key. `null` when it is not. */
export function safeAddress(text: string): string | null {
  const value = text.trim();
  if (!value) return "";
  try {
    const u = new URL(value);
    if (!/^https?:$/.test(u.protocol)) return null;
    if (u.username || u.password || u.search || u.hash) return null;
    return value.replace(/\/+$/, "");
  } catch {
    return null;
  }
}
