import { useState } from "react";
import {
  Button,
  Card,
  StateMessage,
  Tabs,
  TabsList,
  TabsTrigger,
} from "@yuhuanowo/yunui";
import {
  AgentJobCard,
  AgentPlan,
  ContextBreakdown,
  type AgentJobStatus,
  type AgentPlanItem,
  type ContextSegment,
} from "@yuhuanowo/yunui/ai";
import {
  DetailList,
  DetailRow,
  GroupLabel,
  RowList,
  SessionItem,
} from "@yuhuanowo/yunui/patterns";
import {
  ChartNoAxesColumn,
  History,
  ListChecks,
  SquareTerminal,
} from "lucide-react";
import { t } from "../i18n/index.ts";
import { notYet } from "../not-yet.ts";

export interface InspectorPlan {
  id: string;
  title: string;
  status: "running" | "stopped" | "done";
  items: AgentPlanItem[];
}
export interface InspectorJob {
  id: string;
  kind: "agent" | "process";
  name: string;
  status: AgentJobStatus;
  statusText?: string;
  onStop?: () => void;
}
export interface InspectorCheckpoint {
  id: string;
  title: string;
  time: string;
  onRestore?: () => void;
}
export interface InspectorUsage {
  used: number;
  limit?: number;
  segments: ContextSegment[];
  /** Rows under the picture, already worded and formatted by the caller. */
  rows?: { label: string; value: string }[];
  onCompact?: () => void;
}
export interface InspectorData {
  plans?: readonly InspectorPlan[];
  jobs?: readonly InspectorJob[];
  checkpoints?: readonly InspectorCheckpoint[];
  usage?: InspectorUsage;
}

function Empty({
  icon,
  tab,
}: {
  icon: React.ReactNode;
  tab: "plan" | "background" | "checkpoints" | "usage";
}) {
  return (
    <div className="flex flex-1 items-center justify-center">
      <StateMessage
        size="panel"
        icon={icon}
        // i18n-keys: work.inspect.
        title={t(`work.inspect.${tab}Empty`)}
        description={t(`work.inspect.${tab}Help`)}
      />
    </div>
  );
}

const FILTERS = ["all", "running", "done", "stopped"] as const;
type Filter = (typeof FILTERS)[number];

export function PlanPanel({ plans }: { plans: readonly InspectorPlan[] }) {
  const [filter, setFilter] = useState<Filter>("all");
  const of = (f: Filter) =>
    f === "all" ? plans : plans.filter((p) => p.status === f);
  const shown = of(filter);
  return (
    <>
      <Tabs value={filter} onValueChange={(v) => setFilter(v as Filter)}>
        <TabsList className="flex w-full">
          {FILTERS.map((f) => (
            <TabsTrigger
              key={f}
              value={f}
              disabled={f !== "all" && !of(f).length}
              className="flex-1 gap-1 px-1"
            >
              {/* i18n-keys: bench.plan. */}
              {t(`bench.plan.${f}`)}
              <span className="tabular-nums text-muted-foreground">
                {of(f).length}
              </span>
            </TabsTrigger>
          ))}
        </TabsList>
      </Tabs>
      {shown.length ? (
        <div className="mt-3 flex flex-col gap-2">
          {shown.map((plan) => (
            <Card key={plan.id} className="py-1 pr-1">
              <AgentPlan
                items={plan.items}
                status={plan.status}
                collapseWhenDone={false}
                labels={{
                  title: plan.title,
                  count: (done, total) => `${done}/${total}`,
                  pending: t("bench.status.pending"),
                  active: t("bench.status.running"),
                  done: t("bench.status.done"),
                  failed: t("bench.status.failed"),
                  stoppedAfter: (done, total) =>
                    t("bench.stoppedAfter", { done, total }),
                  finished: () => t("bench.status.done"),
                  status: {
                    running: t("bench.status.running"),
                    stopped: t("bench.status.stopped"),
                    done: t("bench.status.done"),
                  },
                }}
              />
            </Card>
          ))}
        </div>
      ) : (
        <Empty icon={<ListChecks />} tab="plan" />
      )}
    </>
  );
}

export function BackgroundPanel({ jobs }: { jobs: readonly InspectorJob[] }) {
  if (!jobs.length) return <Empty icon={<SquareTerminal />} tab="background" />;
  return (
    <div className="flex flex-col gap-4" data-testid="background-panel">
      {(["agent", "process"] as const).map((kind) => {
        const rows = jobs.filter((j) => j.kind === kind);
        if (!rows.length) return null;
        return (
          <section key={kind} className="flex flex-col gap-2">
            {/* i18n-keys: bench.jobs. */}
            <GroupLabel title={t(`bench.jobs.${kind}`)} />
            {/* i18n-keys: bench.status. */}
            {rows.map((job) => (
              <AgentJobCard
                key={job.id}
                title={
                  <span className="block truncate font-mono text-xs">
                    {job.name}
                  </span>
                }
                status={job.status}
                statusText={
                  job.statusText ??
                  (job.status === "done" || job.status === "failed"
                    ? t(`bench.status.${job.status}`)
                    : undefined)
                }
                onCancel={job.onStop}
                labels={{
                  cancel: t("bench.stop"),
                  queued: t("bench.status.pending"),
                  waiting: t("bench.status.pending"),
                  paused: t("bench.status.stopped"),
                  running: t("bench.status.running"),
                  completed: t("bench.status.done"),
                  failed: t("bench.status.failed"),
                  cancelled: t("bench.status.stopped"),
                }}
              />
            ))}
          </section>
        );
      })}
    </div>
  );
}

export function CheckpointPanel({
  checkpoints,
}: {
  checkpoints: readonly InspectorCheckpoint[];
}) {
  if (!checkpoints.length)
    return <Empty icon={<History />} tab="checkpoints" />;
  return (
    <RowList aria-label={t("work.inspect.checkpoints")}>
      {checkpoints.map((point) => (
        <SessionItem
          key={point.id}
          name={point.title}
          time={point.time}
          actions={
            <Button
              size="sm"
              variant="ghost"
              onClick={point.onRestore ?? notYet}
            >
              {t("bench.restoreCheckpoint")}
            </Button>
          }
        />
      ))}
    </RowList>
  );
}

export function UsagePanel({ usage }: { usage?: InspectorUsage }) {
  if (!usage) return <Empty icon={<ChartNoAxesColumn />} tab="usage" />;
  return (
    <div className="flex flex-col gap-4">
      <ContextBreakdown
        used={usage.used}
        limit={usage.limit}
        segments={usage.segments}
        labels={{
          context: t("bench.usage.context"),
          of: (used, limit) => t("bench.usage.of", { used, limit }),
          left: (tokens) => t("bench.usage.left", { tokens }),
          contextUsed: (percent) => t("bench.usage.used", { percent }),
          freeSpace: t("bench.usage.free"),
        }}
      />
      {!!usage.rows?.length && (
        <DetailList>
          {usage.rows.map((row) => (
            <DetailRow key={row.label} label={row.label} value={row.value} />
          ))}
        </DetailList>
      )}
      <Button
        size="sm"
        variant="outline"
        className="w-full"
        onClick={usage.onCompact ?? notYet}
      >
        {t("bench.usage.compact")}
      </Button>
    </div>
  );
}
