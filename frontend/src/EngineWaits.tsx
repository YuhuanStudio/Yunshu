import { RecordList, RecordRow } from "@yuhuanowo/yunui/patterns";
import { SectionCard } from "@yuhuanowo/yunui/patterns";
import type { ReactNode } from "react";
import { Hourglass } from "lucide-react";

import { elapsed, number, type Engine } from "./ui";
import { t, tr } from "./i18n/index.ts";

type Wait = {
  kind: string;
  id: string;
  label: string | null;
  waited_s: number;
  reason: string;
};
type Reported = {
  long_waits?: Wait[];
  fallbacks?: Record<string, number>;
};
const reported = (status: Engine["status"]) =>
  (status ?? {}) as unknown as Reported;

/** What a step down means for the reader, by the engine's name for it (the names go in the tooltip). */
const AREAS: [RegExp, string][] = [
  [/^(spec|mtp|dflash|draft|verify|tree)/, "draft"],
  [
    /^(apc|restore|replay|reference|snapshot|shared_prefix|cache|decode_store|ragged_kv)/,
    "cache",
  ],
  [/^(memory|idle_pressure|pressure|wired|prompt_size)/, "memory"],
  [/^(media|video|audio)/, "media"],
  [/(_failed|_crashed)$/, "failed"],
  [/^(json|batch_output|code_exec|assistant|weight_quant)/, "other"],
];

/** How often the engine left its fastest path since it started, by area; null when the engine does not count it. */
export function slowerPaths(status: Engine["status"]) {
  const all = reported(status).fallbacks;
  if (!all) return null;
  const used = Object.entries(all).filter(([, n]) => n > 0),
    areas: Record<string, number> = {};
  for (const [kind, n] of used) {
    const area = AREAS.find(([re]) => re.test(kind))?.[1] ?? "general";
    areas[area] = (areas[area] ?? 0) + n;
  }
  return {
    count: used.reduce((sum, [, n]) => sum + n, 0),
    kinds: used.map(([kind, n]) => `${kind} ${n}`).join("\n"),
    areas: Object.entries(areas)
      .sort((a, b) => b[1] - a[1])
      // i18n-keys: diagnostics.slower.
      .map(([area, n], _, list) =>
        list.length > 1
          ? `${tr(`diagnostics.slower.${area}`)} ${number(n, 0)}`
          : tr(`diagnostics.slower.${area}`),
      )
      .join(" · "),
  };
}

const reasonKeys: Record<string, string> = {
  "paused while requests are served": "paused",
  "stopped while requests are served": "stopped",
  "waits until no interactive request is served": "interactive",
  "waiting behind an earlier request that is held for memory": "memoryRequest",
  "an interactive request was served in the last moments": "recent",
  "waits for a quiet server": "quiet",
  "a timing measurement is running": "timing",
  "memory is being given back": "memoryReturn",
  waiting: "waiting",
  "host memory pressure is critical": "pressure",
};

function reasonText(reason: string): string {
  const key = reasonKeys[reason];
  if (key) return tr(`diagnostics.waits.reason.${key}`);
  let match = /^waits for (.+)$/.exec(reason);
  if (match) return t("diagnostics.waits.reason.job", { job: match[1] });
  match = /^swap grew ([\d.]+) GiB$/.exec(reason);
  if (match) return t("diagnostics.waits.reason.swap", { size: match[1] });
  match = /^needs ([\d.]+) GiB, ([\d.]+) GiB is free for background work$/.exec(
    reason,
  );
  if (match)
    return t("diagnostics.waits.reason.backgroundMemory", {
      need: match[1],
      free: match[2],
    });
  match =
    /^needs ([\d.]+) GiB, headroom ([\d.]+) GiB \(keeping ([\d.]+) GiB free\)$/.exec(
      reason,
    );
  if (match)
    return t("diagnostics.waits.reason.headroom", {
      need: match[1],
      free: match[2],
      reserve: match[3],
    });
  match =
    /^needs ([\d.]+) GiB, ([\d.]+) GiB free; waiting up to ([\d.]+) s for other programs$/.exec(
      reason,
    );
  if (match)
    return t("diagnostics.waits.reason.otherPrograms", {
      need: match[1],
      free: match[2],
      seconds: match[3],
    });
  return t("diagnostics.waits.reason.other", { reason });
}

/** Work the engine reports as stuck for an hour or more. Nothing is drawn while nothing waits. */
export function EngineWaits({ status }: { status: Engine["status"] }) {
  const waits = reported(status).long_waits ?? [];
  if (!waits.length) return null;
  return (
    <SectionCard
      icon={<Hourglass />}
      title={t("diagnostics.waits.title")}
      description={t("diagnostics.waits.description")}
    >
      <RecordList className="-mx-3" data-testid="engine-waits">
        {waits.map((w) => (
          <RecordRow
            key={`${w.kind}-${w.id}`}
            title={w.label ?? w.id}
            description={<span title={w.reason}>{reasonText(w.reason)}</span>}
            meta={elapsed(w.waited_s)}
          />
        ))}
      </RecordList>
    </SectionCard>
  );
}
