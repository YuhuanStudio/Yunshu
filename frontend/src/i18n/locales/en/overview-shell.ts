import type zh from "../zh-TW/overview-shell.ts";
import type { Shape } from "../../types.ts";

/** The overview strings that stand outside the engine's pages too: loaded with the shell. The rest is overview.ts. */
const overview: Shape<typeof zh> = {
  "fit.unknownSize": "Size unknown, cannot tell whether it fits",
  "fit.unknownFree": "Free memory unknown, cannot tell whether it fits",
  "fit.no": "May not fit: needs about {size} GB, {free} GB system free",
  "fit.tight": "Fits, but tight: needs about {size} GB, {free} GB system free",
  "fit.fits": "Needs about {size} GB, {free} GB system free, fits",
  "health.reason.offline": "Engine unreachable",
  "health.reason.unauthorized":
    "The engine refused the current key, so its state is hidden",
  "health.reason.loadError": "Model load failed: {error}",
  "health.reason.memory": "Memory {pct}% ({used} / {total} GB)",
  "health.reason.pressure": "System memory pressure is high",
  "health.reason.swap": "Swap grew {gb} GB in 5 minutes",
  "health.reason.queueDepth": "{n} requests queued",
  "health.reason.oldestWait": "Oldest wait {s} s",
  "health.reason.errorRate": "Error rate {pct}% over 5 min ({n} requests)",
  "health.reason.fivexx": "{n} 5xx in 5 min",
  "host.title": "This Mac",
  "host.age": "Sampled {n}s ago",
  "host.stale": "No update for {n}s",
  "host.noSample": "No sample yet",
  "host.sourceTip":
    "The engine samples once a second on this machine (IOReport and HID sensors, no root). It is not a wall-socket reading.",
  "host.unknownTip":
    "The engine did not report this value; open Details for the reason.",
  "host.gpuClock": "GPU clock",
  "host.die": "Die temperature",
  "host.thermal": "OS thermal limit",
  "host.thermalNormal": "Normal",
  "host.thermalLimited": "Limited {pct}%",
  "host.thermalLimitedPlain": "Limited",
  "prefill.cached": "Cache hit {n, plural, one {{n} token} other {{n} tokens}}",
  "prefill.computed":
    "Computed {n, plural, one {{n} token} other {{n} tokens}}",
  "prefill.value": "{cached} cached + {done} computed of {prompt} tokens",
  "prefill.valueNoCache": "{done} computed of {prompt} tokens",
  "health.reason.servingPaused":
    "Under maintenance: requests are refused until it ends",
  "health.reason.servingLent":
    "{n, plural, =0 {This Mac is lent to a test for now; a request brings the service back and is answered} one {Bringing the service back, # request waits} other {Bringing the service back, # requests wait}}",
};
export default overview;
