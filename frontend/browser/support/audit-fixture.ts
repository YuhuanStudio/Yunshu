/** Eight models of different developers and kinds, some loaded, some not: the multi-model data the page audit and the table crops run on. */
const GB = 2 ** 30;
export const MODELS = [
  [
    "mlx-community/Qwen3.8-27B-oQ4e-mtp",
    "Qwen3.8-27B",
    "Qwen",
    "llm",
    true,
    27,
  ],
  [
    "mlx-community/gemma-4-12b-it-4bit",
    "Gemma 4 12B IT",
    "Google",
    "vlm",
    true,
    9,
  ],
  [
    "mlx-community/whisper-large-v3-turbo",
    "Whisper Large v3 Turbo",
    "OpenAI",
    "asr",
    false,
    1.6,
  ],
  ["mlx-community/Kokoro-82M-bf16", "Kokoro 82M", "Hexgrad", "tts", true, 0.2],
  ["mlx-community/bge-m3-4bit", "BGE-M3", "BAAI", "embedding", false, 0.4],
  [
    "mlx-community/DeepSeek-V4-Flash-oQ3",
    "DeepSeek V4 Flash",
    "DeepSeek",
    "llm",
    false,
    95,
  ],
  ["mlx-community/GLM-5.3-4bit", "GLM 5.3", "Zhipu AI", "llm", false, 80],
  ["local/my-finetune", "", null, "llm", false, 4],
] as const;

export const status = {
  object: "yunshu.status",
  version: "fixture-1.0",
  state: "ready",
  observe: true,
  uptime_s: 93_784,
  load_error: null,
  models: MODELS.map(([id, name, developer, kind, loaded, gb]) => ({
    id,
    ...(name ? { display_name: name } : {}),
    ...(developer ? { developer } : {}),
    kind,
    type: kind === "llm" ? "text" : kind,
    loaded,
    loading: false,
    pinned: id.includes("Qwen"),
    size_gb: gb,
    expires_in_s: loaded && !id.includes("Qwen") ? 900 : null,
    input_modalities:
      kind === "vlm"
        ? ["text", "image"]
        : kind === "asr"
          ? ["audio"]
          : ["text"],
    output_modalities:
      kind === "tts"
        ? ["audio"]
        : kind === "embedding"
          ? ["embedding"]
          : ["text"],
    context_length: 131072,
    ...(loaded
      ? {
          memory: {
            weights_bytes: gb * GB,
            total_bytes: gb * GB,
            weights_estimated: false,
            apc_bytes: null,
            kv_bytes: null,
          },
          activity: {
            modality: "text",
            active: 0,
            window_s: 60,
            requests: 3,
            total_requests: 30,
            last_t: 1,
            rates: { decode_tps: 41, prefill_tps: 800, ttft_p50_ms: 310 },
            by_modality: {},
            totals: {},
          },
        }
      : {}),
  })),
  memory: {
    active_gb: 37,
    cache_gb: 4,
    peak_gb: 44,
    total_gb: 128,
    pressure: 0.3,
  },
  requests: {
    active: 2,
    queued: 0,
    prefill: 0,
    decode: 2,
    items: [
      {
        request_id: "req_a1",
        elapsed_s: 4.2,
        phase: "decode",
        model: MODELS[0][0],
        prompt_tokens: 3000,
        cached_tokens: 1500,
        completion_tokens: 120,
        tokens_per_second: 41,
      },
      {
        request_id: "req_a2",
        elapsed_s: 1.1,
        phase: "decode",
        model: MODELS[1][0],
        prompt_tokens: 800,
        cached_tokens: 0,
        completion_tokens: 30,
        tokens_per_second: 28,
      },
    ],
  },
  last: {
    request_id: "req_done",
    prompt_tokens: 1000,
    completion_tokens: 201,
    cached_tokens: 250,
    prefill_tps: 800,
    decode_tps: 41,
    ttft_ms: 310,
    t: 1_800_000_000,
    speculative: null,
  },
  throughput: {
    window_s: 60,
    requests: 4,
    prompt_tokens: 4000,
    completion_tokens: 800,
    live_decode_tps: 34,
    cold_prefill_tps: 800,
    window_decode_tps: 35,
  },
};
