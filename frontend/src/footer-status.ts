import { connectionTone } from "./connection-tone.ts";
import { memoryPairText } from "./byte-format.ts";
import type { EngineStatus } from "./api.ts";
import {
  activity,
  idleDetail,
  phaseLabels,
  prefillProgressText,
} from "./engineView.ts";
import { offlineCause } from "./errors.ts";
import { pauseText } from "./pause-text.ts";
import { has, t, tr } from "./i18n/index.ts";
import { fixed } from "./i18n/format.ts";
import type { EngineConnectionPhase } from "./useEngine.ts";
import type { MemoryLedgerData } from "./memory-api.ts";

/**
 * The footer shows what is true NOW: the engine, what it is doing, the machine.
 * Last-request figures belong to the Requests page. Each pill is two words plus a
 * tooltip sentence; a pill with nothing to say is not produced.
 */
export type PillTone = "neutral" | "success" | "warning" | "danger";
export interface FooterPill {
  key: string;
  label: string;
  value?: string;
  tone: PillTone;
  dot: boolean;
  help: string;
  /** The value is a name or a cause, not a live reading: drawn as plain text (no per-number width hold). */
  plain?: boolean;
  /** A live number the band draws (paced like every readout) instead of `value`. */
  tween?: { value: number; digits: number; suffix: string };
}

const finite = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v);

const n = (v: number, d = 0) => fixed(v, d);

export const MEMORY_WARN = 0.8;
export const MEMORY_DANGER = 0.92;

const pressureKey: Record<string, string> = {
  normal: "normal",
  warn: "warn",
  warning: "warn",
  critical: "critical",
};
export const pressureText = (level: string) =>
  pressureKey[level]
    ? tr(`shell.footer.pressure.${pressureKey[level]}`)
    : level;

export function uptimeText(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d > 0) return t("shell.footer.uptime.dh", { d, h });
  if (h > 0) return t("shell.footer.uptime.hm", { h, m });
  if (m > 0) return t("shell.footer.uptime.m", { m });
  return t("shell.footer.uptime.s", { s });
}

type BusyMeter = { busy_seconds?: unknown; uptime_seconds?: unknown };
const slices = (gpu: unknown, id: string): BusyMeter | null => {
  const entry = (gpu as Record<string, unknown> | undefined)?.[id];
  const m = (entry as { slices?: unknown } | null | undefined)?.slices;
  return m && typeof m === "object" ? (m as BusyMeter) : null;
};

/**
 * GPU busy fraction between two status samples, from the engine's cumulative
 * busy seconds (the status `gpu` field). The busiest loaded engine wins; null
 * when the engine does not account busy time or the samples are not comparable.
 */
export function gpuBusyFraction(
  earlier: EngineStatus | null | undefined,
  later: EngineStatus | null | undefined,
): number | null {
  if (!earlier?.gpu || !later?.gpu) return null;
  let best: number | null = null;
  for (const id of Object.keys(later.gpu)) {
    const a = slices(earlier.gpu, id);
    const b = slices(later.gpu, id);
    if (!a || !b) continue;
    if (
      !finite(a.busy_seconds) ||
      !finite(b.busy_seconds) ||
      !finite(a.uptime_seconds) ||
      !finite(b.uptime_seconds)
    )
      continue;
    const wall = b.uptime_seconds - a.uptime_seconds;
    if (wall <= 0.5) continue;
    const f = Math.min(
      Math.max((b.busy_seconds - a.busy_seconds) / wall, 0),
      1,
    );
    best = best == null ? f : Math.max(best, f);
  }
  return best;
}

export interface FooterInput {
  phase: EngineConnectionPhase;
  errorStatus: number | null;
  status: EngineStatus | null;
  /** Busy fraction 0-1 over the last few polls, or null when unknown. */
  gpuBusy: number | null;
  ledger: MemoryLedgerData | null;
  /** Set while the unreachable engine is a routine restart or switch (--engine auto). */
  calm?: "restarting" | "switching" | "paused";
}

export function footerPills(input: FooterInput): FooterPill[] {
  const { phase, status } = input;
  const pills: FooterPill[] = [];
  if (phase !== "online" || !status) {
    const cause = offlineCause(phase, input.errorStatus);
    const text =
      phase === "connecting"
        ? t("shell.footer.engine.connecting")
        : phase === "unauthorized"
          ? t("shell.footer.engine.unauthorized")
          : t("shell.footer.engine.offline");
    if (phase === "offline" && input.calm) {
      pills.push({
        key: "engine",
        label: t(
          input.calm === "restarting"
            ? "shell.engine.live.restarting"
            : input.calm === "paused"
              ? "shell.engine.live.paused"
              : "shell.engine.live.switching",
        ),
        tone: connectionTone(phase, input.calm),
        dot: true,
        help: t("shell.footer.engine.help", { state: cause.short }),
      });
      return pills;
    }
    pills.push({
      key: "engine",
      label: text,
      plain: true,
      value: phase === "offline" ? cause.short : undefined,
      tone: connectionTone(phase, input.calm),
      dot: true,
      help: t("shell.footer.engine.help", { state: cause.short }),
    });
    return pills;
  }

  const loaded = status.models.filter((m) => m.loaded);
  const first = loaded[0]?.id.split("/").filter(Boolean).at(-1);
  const paused = status.serving_paused;
  pills.push({
    key: "engine",
    label: paused
      ? t("shell.engine.live.paused")
      : t("shell.footer.engine.running"),
    plain: true,
    value: first
      ? loaded.length > 1
        ? `${first} +${loaded.length - 1}`
        : first
      : undefined,
    tone: paused ? "neutral" : "success",
    dot: true,
    help: paused
      ? pauseText(status)
      : t("shell.footer.engine.okHelp", {
          version: status.version,
          uptime: uptimeText(status.uptime_s),
        }) +
        (loaded.length
          ? t("shell.footer.engine.loadedList", {
              models: loaded
                .map((m) => m.id.split("/").filter(Boolean).at(-1))
                .join(t("shell.footer.engine.listSep")),
            })
          : t("shell.footer.engine.noModel")),
  });

  const mem = status.memory;
  // One source per view: the engine status (3 s) feeds the sidebar, the overview
  // and this band. The host ledger (5 s) only adds pressure and swap, never a second GB figure.
  const total = finite(mem.total_gb) ? mem.total_gb : input.ledger?.total_gb;
  const active = finite(mem.active_gb)
    ? mem.active_gb
    : input.ledger?.mlx.active_gb;
  if (finite(active) && finite(total) && total > 0) {
    const level = input.ledger?.host.pressure_level ?? null;
    const usage = active / total;
    const tone: PillTone =
      level === "critical" || usage > MEMORY_DANGER
        ? "danger"
        : level === "warn" || level === "warning" || usage > MEMORY_WARN
          ? "warning"
          : "neutral";
    const levelText = level ? pressureText(level) : null;
    pills.push({
      key: "memory",
      label: t("shell.footer.memory.label"),
      value: memoryPairText(active, total),
      tone,
      dot: true,
      help:
        t("shell.footer.memory.help", {
          active: n(active, 1),
          total: n(total, 0),
          pct: n(usage * 100),
        }) +
        (levelText
          ? t("shell.footer.memory.pressure", { level: levelText })
          : "") +
        t("shell.footer.sentenceEnd") +
        t("shell.footer.memory.source"),
    });
  }
  const raw = activity(status);
  // Same rule as the top pill: a held "decode" with nothing decoding and no speed is idle.
  const a =
    raw.phase === "decode" && raw.decodeNow == null && raw.counts.active === 0
      ? { ...raw, phase: "idle" as const }
      : raw;
  let value: string | undefined;
  const tween =
    a.phase === "decode" && a.decodeNow != null
      ? { value: a.decodeNow, digits: 0, suffix: " tok/s" } // i18n-ignore
      : undefined;
  if (a.phase === "decode")
    value = a.decodeNow != null ? `${n(a.decodeNow)} tok/s` : "—";
  else if (a.phase === "prefill")
    value =
      prefillProgressText(a) ??
      (a.preparing ? t("shell.engine.phase.starting") : "—");
  if (a.phase === "idle")
    value = idleDetail(status, Date.now(), true) ?? undefined;
  const loadingModel =
    a.phase === "idle" ? status.models.find((m) => m.loading) : undefined;
  if (loadingModel)
    value =
      loadingModel.id.split("/").filter(Boolean).at(-1) ?? loadingModel.id;
  pills.push({
    key: "now",
    label: loadingModel ? t("shell.engine.live.loading") : phaseLabels[a.phase],
    plain: !!loadingModel,
    value,
    // The same state-to-colour map as the top pill: decode green, other work amber, idle no dot.
    tone:
      a.phase === "decode"
        ? "success"
        : a.phase === "idle" && !loadingModel
          ? "neutral"
          : "warning",
    dot: a.phase !== "idle" || !!loadingModel,
    tween,
    help:
      a.phase === "idle"
        ? t("shell.footer.now.help.idle")
        : a.phase === "decode"
          ? t("shell.footer.now.help.decode")
          : a.phase === "prefill"
            ? t("shell.footer.now.help.prefill")
            : t("shell.footer.now.help.queued"),
  });
  // The live phase pill changes width with the phase, so it goes last: nothing after it moves.
  // While paused the engine pill already says so: no second "Idle" beside it.
  const popped = pills.pop()!;
  const nowPill = paused && a.phase === "idle" ? null : popped;
  pills.push({
    key: "load",
    label: t("shell.footer.load.label"),
    // Always both numbers: a queue appearing or emptying must not add or drop a word. The band
    // (HugWidth) keeps the width while a digit count flickers.
    value:
      t("shell.footer.load.both", {
        active: a.counts.active,
        queued: a.counts.queued,
      }) +
      (a.counts.waiting > 0
        ? t("shell.footer.load.waiting", { n: a.counts.waiting })
        : ""),
    tone: "neutral",
    dot: false,
    help:
      t("shell.footer.load.help", {
        active: a.counts.active,
        queued: a.counts.queued,
      }) +
      (a.counts.waiting > 0
        ? t("shell.footer.load.waitingHelp", { n: a.counts.waiting })
        : ""),
  });
  const swap = input.ledger?.host.swap_used_gb;
  if (finite(swap) && swap >= 0.05)
    pills.push({
      key: "swap",
      label: t("shell.footer.swap.label"),
      value: `${n(swap, 1)} GB`,
      tone: "neutral",
      dot: false,
      help: t("shell.footer.swap.help"),
    });
  if (input.gpuBusy != null)
    pills.push({
      key: "gpu",
      label: t("shell.footer.gpu.label"),
      value: `${n(input.gpuBusy * 100)}%`,
      tone: "neutral",
      dot: false,
      help: t("shell.footer.gpu.help"),
    });
  if (nowPill) pills.push(nowPill);

  return pills;
}
