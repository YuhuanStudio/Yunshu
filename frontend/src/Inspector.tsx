import { useState } from "react";
import { IconButton, Tabs, TabsList, TabsTrigger } from "@yuhuanowo/yunui";
import {
  ChartNoAxesColumn,
  History,
  ListChecks,
  SquareTerminal,
  X,
} from "lucide-react";
import {
  BackgroundPanel,
  CheckpointPanel,
  PlanPanel,
  UsagePanel,
  type InspectorData,
} from "./bench/InspectorPanels.tsx";
import { useChatUsage } from "./chat-notes.ts";
import { t, useLocale } from "./i18n/index.ts";

const TABS = [
  ["plan", ListChecks],
  ["background", SquareTerminal],
  ["checkpoints", History],
  ["usage", ChartNoAxesColumn],
] as const;
type Tab = (typeof TABS)[number][0];

/** Beside a conversation, on the window's own ground: its plan, what runs in the background, checkpoints and usage. */
export default function Inspector({
  onClose,
  plans = [],
  jobs = [],
  checkpoints = [],
  usage,
}: { onClose: () => void } & InspectorData) {
  useLocale();
  const chat = useChatUsage();
  const [tab, setTab] = useState<Tab>("plan");
  const counts: Record<Tab, number> = {
    plan: plans.length,
    background: jobs.filter((j) => j.status === "running").length,
    checkpoints: checkpoints.length,
    usage: 0,
  };
  return (
    <aside
      className="flex min-h-0 w-72 shrink-0 flex-col gap-3 pl-4 pr-1 max-md:hidden"
      data-testid="inspector"
      aria-label={t("shell.top.inspector")}
    >
      <div className="flex items-center justify-between gap-2 py-1">
        <Tabs value={tab} onValueChange={(v) => setTab(v as Tab)}>
          <TabsList aria-label={t("shell.top.inspector")} className="flex">
            {TABS.map(([id, Icon]) => {
              // i18n-keys: work.inspect.
              const label = t(`work.inspect.${id}`);
              return (
                <TabsTrigger
                  key={id}
                  value={id}
                  title={label}
                  aria-label={label}
                  data-testid={`insp-tab-${id}`}
                >
                  <span className="flex items-center gap-1">
                    <Icon aria-hidden size={14} />
                    {id === tab && <span>{label}</span>}
                    {counts[id] > 0 && (
                      <span className="tabular-nums text-muted-foreground">
                        {counts[id]}
                      </span>
                    )}
                  </span>
                </TabsTrigger>
              );
            })}
          </TabsList>
        </Tabs>
        <IconButton
          size="sm"
          label={t("work.inspect.hide")}
          icon={<X size={16} />}
          onClick={onClose}
        />
      </div>
      <div className="flex min-h-0 flex-1 flex-col overflow-y-auto pb-3">
        {tab === "plan" ? (
          <PlanPanel plans={plans} />
        ) : tab === "background" ? (
          <BackgroundPanel jobs={jobs} />
        ) : tab === "checkpoints" ? (
          <CheckpointPanel checkpoints={checkpoints} />
        ) : (
          <UsagePanel usage={usage ?? chat ?? undefined} />
        )}
      </div>
    </aside>
  );
}
