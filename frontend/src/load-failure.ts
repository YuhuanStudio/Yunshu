import { t, type Key } from "./i18n/index.ts";

/**
 * Why a model did not load, for the reader. The engine sends its own English sentence; the known causes
 * are told in the page's language, and the sentence itself stays beside it as the detail.
 */
const CAUSES: [RegExp, Key][] = [
  [/needs its own Python code/i, "models.failure.remoteCode"],
  [/tokenizer|processor_config/i, "models.failure.tokenizer"],
  [
    /no safetensors|no such file|not found|no module to carry|missing (parameters|tensors|model-)|incomplete|truncated|invalid header/i,
    "models.failure.files",
  ],
  [
    /cannot free|needs [\d.]+ GiB|out of memory|insufficient memory|waited .* for room|\bmemory\b/i,
    "models.failure.memory",
  ],
  [/drafter|does not generate text/i, "models.failure.part"],
  [
    /model_type|not supported|not served|unsupported|does not name|no language model/i,
    "models.failure.architecture",
  ],
  [/quantiz|KV precision/i, "models.failure.quantization"],
  [/cancelled|shutting down/i, "models.failure.stopped"],
];
const DOWNLOAD_CAUSES: [RegExp, Key][] = [
  [/\b40[13]\b|gated|unauthor|forbidden|token/i, "downloads.failure.access"],
  [/\b404\b|not found/i, "downloads.failure.missing"],
  [/no space|disk|errno 28|quota/i, "downloads.failure.disk"],
  [
    /connect|timed? ?out|reset|network|resolve|\bssl\b|\b5\d\d\b/i,
    "downloads.failure.network",
  ],
];
const told = (causes: [RegExp, Key][], raw: string, other: Key): string =>
  t(causes.find(([re]) => re.test(raw))?.[1] ?? other);

export const loadFailure = (raw: string) =>
  told(CAUSES, raw, "models.failure.unknown");
/** The same for a download. */
export const downloadFailure = (raw: string) =>
  told(DOWNLOAD_CAUSES, raw, "downloads.failure.unknown");
