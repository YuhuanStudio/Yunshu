# Historical guide snapshot

Retained from `dca4e7974` during consolidation. This is a preservation record, not current configuration guidance. Read the [maintained guide](../../../frontend/docs/guides/telemetry.mdx).

# Apple Silicon host telemetry


> Console docs: the maintained, translated version of this page is `/docs/guides/telemetry` (source `frontend/docs/guides/telemetry.mdx`). This file stays as the repository-side reference read by tooling.
`YUNSHU_TELEMETRY=on` enables a local 1 Hz background sampler. It requires no root,
never imports MLX, and makes native calls only on `yunshu-host-telemetry`, outside
the inference executor. `YUNSHU_TELEMETRY_INTERVAL_S` changes the interval; restart
the server after changing either setting. Default is off: the M5 27B A/B (1K and 32K, 5 reps) showed identical decode speed within noise but a small, consistent follow-up TTFT cost at 1K prose (+1.8%, about 11 ms) and a borderline -0.4% decode at 32K code, so it is opt-in. No samples leave the machine.

The implementation derives IOReport and HID access from
[pierre427/mlx2](https://github.com/pierre427/mlx2), Apache-2.0, revision
`92ada04cc7a59c3263e214b0a1127924fedd52db`; see THIRD_PARTY_NOTICES.md and vendor.json.

## Host API and CLI

`GET /v1/yunshu/host` is a console read (`can_infer`: open with no token configured, token-gated once one is set).
It preserves `thermal`, `power`, `memory`, and `memory_pressure` (15-second cache)
and adds `telemetry` with an independent 1 Hz cache:

```json
{
  "telemetry": {
    "state": "ok",
    "sampled_at": 1791400000.0,
    "interval_s": 1.0,
    "watts": {"cpu": 5.0, "gpu": 30.0, "ane": 0.0, "dram": 2.0, "reported_domains_sum": 37.0},
    "gpu": {"frequency_mhz": 900.0, "active_residency_ratio": 0.75},
    "temperature": {"state": "ok", "die_max_c": 70.0, "die_mean_c": 65.0, "battery_c": null},
    "reasons": {}
  }
}
```

Power is interval energy divided by elapsed seconds. `reported_domains_sum` adds the
reported CPU/GPU/ANE/DRAM channels; it is neither SoC package power nor wall-plug power. GPU MHz is weighted
by active DVFS residency; active residency ratio includes idle residency in its denominator.
The frequency table is accepted only if it matches contiguous P1..Pn states.
Missing counters are null with reasons, never invented zeroes. Unavailable,
disabled, or stale telemetry returns `state: unknown` with `reason`. Partial
power coverage returns `state: partial`; temperature can independently be unknown.

`yunshu top` shows the thermal state from these cached fields (read with the configured API key).
`yunshu top --once` prints one frame; `yunshu --json top` emits one JSON snapshot.
Unknown values remain visible. The CLI does not sample hardware itself.

## Request energy estimates

`x_yunshu.energy` and `/v1/yunshu/requests/recent` expose schema
`yunshu.energy.v1`. `RunStats.energy` is populated by the gateway off the MLX
thread. Each `prefill` / `decode` object reports `joules`, `joules_per_token`,
`gpu_watts_mean`, `coverage_ratio`, and `extrapolated_s`. Prefill uses uncached
prompt tokens; decode uses generated tokens. The prefill-end timestamp, or first
token when unavailable, separates phases. Queue time is excluded.

The method `host_window_gpu_plus_dram` integrates sampled GPU+DRAM power, clipping
intervals at phase boundaries. The unfinished tail uses the latest power for at
most two sampling intervals. Short phases are estimates at sampler resolution.
Missing coverage, stale readings, and absent phase clocks return null joules with
a reason. CPU and ANE are reported separately and excluded from request energy.
History is bounded to 7,200 intervals; requests older than that can lose coverage.

These are host energy windows including background activity and idle power.
Concurrent requests have overlapping windows; they are not independently metered
and summing receipts can count the same host energy more than once. Receipts
explicitly identify this limitation. Use serial benchmark cells for efficiency
comparisons. Cancellation reports only observed engine timing, not a forecast.

## Prometheus and benchmarks

The existing authenticated `/metrics` scrape adds:

- `yunshu_gpu_watts`, `yunshu_reported_domains_watts`
- `yunshu_gpu_frequency_mhz`, `yunshu_gpu_active_residency_ratio`
- `yunshu_die_temperature_celsius` (maximum die temperature)
- `yunshu_request_energy_joules_total{phase="prefill|decode"}` (session sum of estimates)

Unknown gauges are omitted. The request counter is updated once at request
completion, never on scrapes. It has the overlapping-window caveat above.

tfbench request cells retain the complete receipt plus decode `joules_per_token`
and `gpu_watts_mean`. The old `yv` speed cells reported their per-arm medians under
`efficiency`; they did not decide speed acceptance. Engines without this extension
return null efficiency. Enable telemetry on both arms for efficiency comparisons.
For sampler overhead, compare an explicitly off baseline with an explicitly on
candidate, using pinned distinct commit SHAs and at least three interleaved reps
at 1K and 32K. A positive speed verdict alone does not prove sensors worked;
check the real-run host evidence too.

`scripts/research/telemetry_probe.py` (run through `yunshu-verify probe telemetry`, see the [probe table](../../guides/VERIFICATION.md#probe-scripts-that-run-directly))
runs the real sensor/receipt probe as a candidate-only correctness check (no quiet timing admission).
The overhead comparison is an `ab` run with telemetry on both arms (`--suite quick --reps 3`). Small-model pilots use spec off;
27B probes require the logged MTP mode.

## macOS 27 power-counter compatibility

On macOS 27, Energy Model CPU/ANE counters can freeze without Apple's entitlement.
Yunshu uses macmon's driver-qualified CLPC scalar IOReport catalog for macOS 27
(qualified upstream on 27.0/27.0.1), preferring valid CLPC CPU/GPU/ANE deltas over
legacy values. Unknown driver/OS catalogs are never guessed. CPU/ANE values on
macOS 27+ are unknown with a reason when no valid qualified CLPC delta exists;
other valid Energy Model domains remain available. This avoids reporting a
frozen zero as measured power. All descriptors, samples and registry objects are
released. No root, Apple entitlement, SMC access or MLX calls are needed.

The catalog and descriptor format derive from
[vladkens/macmon](https://github.com/vladkens/macmon), MIT, revision
`7df49f55d9a1b9072e31fc8ba991abda84593563`; the full MIT notice is retained.
CPU channels ending in `CPU Energy` and ANE/DRAM channel families are aggregated;
a malformed unit or negative delta invalidates that domain. Die temperature
prefers HID `tdie` sensors, falling back to `pACC/eACC/GPU MTR Temp Sensor` names
when no tdie values exist, without mixing sensor families.

`yunshu-verify probe telemetry-tiny` runs the pinned small-model pilot (no checkpoint argument) before the
27B sensor probe, `yunshu-verify probe telemetry --model DIR`. The probe
collects the closing interval after short requests. Sampling timestamps are taken
before CF parsing, so phase windows remain contiguous; uncovered sub-millisecond
phases never become invented zero-joule readings. For the overhead decision use
`--speed-tol 0`: consistent costs beyond measured noise select default off.

The `telemetry-overhead` suite and the `preflight` / `telemetry*` A/B stages were dropped
(`python/yunshu_verify/yv_retired.toml`); the overhead comparison is the `ab` run described above.

## Console change feed

The web console does not poll on timers. Each open tab holds one server-sent-event stream,
`GET /v1/yunshu/events?topics=status,host,memory,requests,downloads` (through the console process,
which streams it unchanged). The engine runs one sampler per topic while any tab wants it, calls the
same function the polled endpoint runs, and sends the payload only when it changed (a heartbeat
re-send every 10 s keeps uptime and ages fresh). Status is sampled at 4 Hz while a request runs and
1 Hz otherwise; a slow tab receives the newest payload and a `skipped` count, never a queue.
Each connection starts with `hello` (the engine's `boot_id`) and a full snapshot, so reconnecting
after a restart needs no cursor. Auth is the polled endpoints' own (`can_infer`).

If the stream is refused (older engine), dies, or goes quiet for 13 s, the console polls exactly as
before and retries the stream with backoff; a tab hidden for 20 s closes its stream. Open the
console with `?push=0` to force polling. `frontend/scripts/push-bench.mjs` and
`scripts/research/front_push_bench.py` measure requests per tab, server CPU, event-to-screen
latency and reconnect against a real engine.
