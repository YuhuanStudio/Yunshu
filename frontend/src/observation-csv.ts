import type { EngineHistoryPoint } from "./useEngine";

export function observationCsv(history: readonly EngineHistoryPoint[]): string {
  const header = [
    "observed_at",
    "live_decode_tps",
    "window_decode_tps",
    "cold_prefill_tps",
    "window_s",
    "active_requests",
    "metal_active_gb",
    "metal_cache_gb",
  ];
  const rows = history.map(({ at, status: s }) => [
    new Date(at).toISOString(),
    s.throughput.live_decode_tps,
    s.throughput.window_decode_tps,
    s.throughput.cold_prefill_tps,
    s.throughput.window_s,
    s.requests.active,
    s.memory.active_gb,
    s.memory.cache_gb,
  ]);
  const cell = (value: unknown) => {
    const text = String(value ?? "");
    return (
      '"' +
      (/^[\s]*[=+\-@]/.test(text) ? "'" + text : text).replaceAll('"', '""') +
      '"'
    );
  };
  return (
    "\uFEFF" +
    [header, ...rows].map((row) => row.map(cell).join(",")).join("\r\n")
  );
}
