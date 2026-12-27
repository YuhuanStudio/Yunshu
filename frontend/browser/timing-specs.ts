// Specs whose assertions depend on the machine keeping up: frame counts over a window, animation rate, layout-shift and layout-stability under
// live updates, motion smoothness, a replay of real load. Under background QoS (E-cores) they record too few frames and fail for reasons unrelated
// to the code (live-jump 171-175 frames vs 300 required, 11-29). scripts/dev/cpu-heavy runs the suite as two passes: everything else at background
// QoS right away, then these at normal priority, never beside a GPU timing job. A spec belongs here when it asserts frames, motion, layout shift
// or a time budget; a mixed spec stays out (split the spec, do not list it). tests/timing-specs.test.ts checks the list against the files.
export const TIMING_SPECS: string[] = [
  "band-strip.spec.ts",
  "burst-cls.spec.ts",
  "pacing-guard.spec.ts",
  "chat-layout.spec.ts",
  "layout-stability.spec.ts",
  "live-animation-rate.spec.ts",
  "live-jump.spec.ts",
  "island-motion.spec.ts",
  "live-motion.spec.ts",
  "live-stability.spec.ts",
  "logs-tail.spec.ts",
  "real-load-replay.spec.ts",
  "request-story.spec.ts",
  "requests-views.spec.ts",
  "tablet-motion.spec.ts",
];
