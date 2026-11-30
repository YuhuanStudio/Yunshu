/** The pure verdict of a frame-pacing comparison (no Playwright import: node tests use it). See pacing.ts. */
const quantile = (values: number[], q: number) => {
  const s = [...values].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(s.length * q))];
};
const fpsOf = (d: number[]) => (d.length * 1000) / d.reduce((a, b) => a + b, 0);

export const PACING = {
  /** the scene keeps at least this share of the idle reference rate */
  share: 0.5,
  /** real jank on any host: under this many frames per second the scene fails whatever the reference says */
  floorFps: 10,
  /** a reference slower than this cannot resolve a stall: fail closed */
  minRefFps: 20,
};

export interface PacingVerdict {
  refFps: number;
  sceneFps: number;
  p95: number;
  longFrames: number;
  longLimit: number;
  failures: string[];
}

export function pacingVerdict(scene: number[], ref: number[]): PacingVerdict {
  if (scene.length < 30 || ref.length < 30)
    throw Error(`incomplete frame recording (${scene.length} / ${ref.length})`);
  const refFps = fpsOf(ref);
  if (refFps < PACING.minRefFps)
    throw Error(
      `pacing reference unusable: the idle page runs at ${refFps.toFixed(1)} fps (run the timing specs at normal priority)`,
    );
  const cadence = quantile(ref, 0.5);
  const sceneFps = fpsOf(scene);
  const stall = Math.max(120, cadence * 6);
  const long = scene.filter((d) => d > stall).length;
  const refLongRate = ref.filter((d) => d > stall).length / ref.length;
  const longLimit =
    Math.ceil(refLongRate * scene.length + 0.01 * scene.length) + 2;
  const p95 = quantile(scene, 0.95);
  const failures: string[] = [];
  const minFps = Math.max(PACING.floorFps, PACING.share * refFps);
  if (sceneFps < minFps)
    failures.push(
      `scene ${sceneFps.toFixed(1)} fps < ${minFps.toFixed(1)} (${PACING.share * 100}% of the idle ${refFps.toFixed(1)}, floor ${PACING.floorFps})`,
    );
  if (long > longLimit)
    failures.push(
      `${long} frames longer than ${stall.toFixed(0)} ms (limit ${longLimit})`,
    );
  return { refFps, sceneFps, p95, longFrames: long, longLimit, failures };
}
