import { SectionCard, type Engine } from "./ui";
import { Hourglass } from "lucide-react";
import { elapsed, number } from "./ui";
import { has, t, tr } from "./i18n/index.ts";

type Wait = {
  kind: string;
  id: string;
  label: string | null;
  waited_s: number;
  reason: string;
};

/** What the engine reports as slow: background work stuck for an hour, and steps down to a slower
 *  path. Nothing is drawn while there is nothing to report. */
const fallbackLabels: Record<
  string,
  | "apcFullRestore"
  | "specOffGrammar"
  | "apcReference"
  | "specUnsupported"
  | "mtpHeadMissing"
  | "dflashUnusable"
  | "apcLookupFailed"
  | "apcStoreFailed"
> = {
  apc_full_restore: "apcFullRestore",
  spec_off_for_grammar: "specOffGrammar",
  apc_reference: "apcReference",
  spec_unsupported: "specUnsupported",
  mtp_head_missing: "mtpHeadMissing",
  dflash_drafter_unusable: "dflashUnusable",
  apc_lookup_failed: "apcLookupFailed",
  apc_store_failed: "apcStoreFailed",
};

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
  return reason;
}

export function EngineWaits({ status }: { status: Engine["status"] }) {
  const raw = status as unknown as {
    long_waits?: Wait[];
    fallbacks?: Record<string, number>;
  } | null;
  const waits = raw?.long_waits ?? [];
  const fallbacks = Object.entries(raw?.fallbacks ?? {}).filter(
    ([, count]) => count > 0,
  );
  if (!waits.length && !fallbacks.length) return null;
  return (
    <SectionCard icon={Hourglass} title={t("diagnostics.waits.title")}>
      <div className="space-y-3 text-sm" data-testid="engine-waits">
        {waits.length > 0 && (
          <ul className="space-y-1">
            {waits.map((w) => (
              <li key={`${w.kind}-${w.id}`} className="break-words">
                {t("diagnostics.waits.long", {
                  what: w.label ?? w.id,
                  time: elapsed(w.waited_s),
                })}
                <span
                  className="text-xs text-muted-foreground"
                  title={w.reason}
                >
                  {" · "}
                  {reasonText(w.reason)}
                </span>
              </li>
            ))}
          </ul>
        )}
        {fallbacks.length > 0 && (
          <div>
            <p className="text-muted-foreground">
              {t("diagnostics.waits.fallbacks")}
            </p>
            <ul className="mt-1 space-y-1">
              {fallbacks.map(([kind, count]) => (
                <li key={kind} className="flex justify-between gap-3">
                  <span className="min-w-0 break-words" title={kind}>
                    {fallbackLabels[kind]
                      ? t(`diagnostics.waits.${fallbackLabels[kind]}`)
                      : has(`diagnostics.fallback.${kind}`)
                        ? tr(`diagnostics.fallback.${kind}`)
                        : kind}
                  </span>
                  <span className="tabular-nums">{number(count)}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </SectionCard>
  );
}
