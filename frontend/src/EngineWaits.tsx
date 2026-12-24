import type { ReactNode } from "react";
import { Hourglass } from "lucide-react";
import { SectionCard, elapsed, number, type Engine } from "./ui";
import { has, t, tr } from "./i18n/index.ts";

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

const fallbackLabels: Record<string, string> = {
  apc_full_restore: "apcFullRestore",
  spec_off_for_grammar: "specOffGrammar",
  apc_reference: "apcReference",
  spec_unsupported: "specUnsupported",
  mtp_head_missing: "mtpHeadMissing",
  dflash_drafter_unusable: "dflashUnusable",
  apc_lookup_failed: "apcLookupFailed",
  apc_store_failed: "apcStoreFailed",
};

/** How often the engine stepped down to a slower path since it started, and which paths; null when the engine does not count them. */
export function slowerPaths(status: Engine["status"]) {
  const all = reported(status).fallbacks;
  if (!all) return null;
  const used = Object.entries(all)
    .filter(([, count]) => count > 0)
    .sort((a, b) => b[1] - a[1]);
  return {
    count: used.reduce((n, [, count]) => n + count, 0),
    names: used
      .map(([kind, count]) => {
        // i18n-keys: diagnostics.waits.
        // i18n-keys: diagnostics.fallback.
        const name = fallbackLabels[kind]
          ? tr(`diagnostics.waits.${fallbackLabels[kind]}`)
          : has(`diagnostics.fallback.${kind}`)
            ? tr(`diagnostics.fallback.${kind}`)
            : kind;
        return used.length > 1 ? `${name} ${number(count, 0)}` : name;
      })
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

/** A name, what is known about it, and a figure: three columns, on a phone the note goes under the name. */
export function NoteRow({
  name,
  note,
  title,
  figure,
}: {
  name: string;
  note: ReactNode;
  title?: string;
  figure: ReactNode;
}) {
  return (
    <li className="grid grid-cols-[minmax(0,1fr)_auto] items-baseline gap-x-4 gap-y-0.5 py-2 text-sm sm:grid-cols-[minmax(0,2fr)_minmax(0,3fr)_minmax(7rem,auto)]">
      <span className="truncate font-medium" title={name}>
        {name}
      </span>
      <span className="text-right tabular-nums sm:order-last">{figure}</span>
      <span
        className="text-xs text-muted-foreground max-sm:col-span-2"
        title={title}
      >
        {note}
      </span>
    </li>
  );
}

/** Work the engine reports as stuck for an hour or more. Nothing is drawn while nothing waits. */
export function EngineWaits({ status }: { status: Engine["status"] }) {
  const waits = reported(status).long_waits ?? [];
  if (!waits.length) return null;
  return (
    <SectionCard
      icon={Hourglass}
      title={t("diagnostics.waits.title")}
      description={t("diagnostics.waits.description")}
    >
      <ul className="-mb-2" data-testid="engine-waits">
        {waits.map((w) => (
          <NoteRow
            key={`${w.kind}-${w.id}`}
            name={w.label ?? w.id}
            note={reasonText(w.reason)}
            title={w.reason}
            figure={elapsed(w.waited_s)}
          />
        ))}
      </ul>
    </SectionCard>
  );
}
