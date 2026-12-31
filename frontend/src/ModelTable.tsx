import { Progress, StatusIndicator } from "@yuhuanowo/yunui";
import { DataTable } from "@yuhuanowo/yunui/patterns";
import { Pin } from "lucide-react";
import type { ComponentProps, ReactNode } from "react";
import { FishAudioNotice } from "./FishAudioNotice";
import { FitHint } from "./FitHint";
import { LoadFailure } from "./LoadFailure";
import { LoadingElapsed } from "./loading-clock";
import { MemoryTakenNotice } from "./MemoryTakenNotice";
import { ModelName } from "./ModelName";
import { ModelSize } from "./ModelSize";
import { ModelActivityCell } from "./ModelsActivity";
import { StatusDot } from "./StatusDot";
import { tableLabels } from "./data-table-labels";
import { t } from "./i18n/index.ts";
import { fitVerdict } from "./memory-api";
import { modelState, retention } from "./model-state";
import { modelLabel, type Model } from "./ui";

export type BulkAction = NonNullable<
  ComponentProps<typeof DataTable>["bulkActions"]
>[number];

/** What is wrong with a model's files, under its name. */
export const DiskProblem = ({ text }: { text: string }) => (
  <StatusIndicator status="away">
    <span className="break-words text-muted-foreground">{text}</span>
  </StatusIndicator>
);

const dot = (m: Model) =>
  m.error || m.disk?.problem
    ? "failed"
    : m.loading
      ? "prefill"
      : m.loaded
        ? "done"
        : "queued";

function State({ model }: { model: Model }) {
  return (
    <div className="relative flex w-full items-center justify-center gap-1.5">
      <StatusDot
        tone={dot(model)}
        label={
          model.disk?.problem
            ? t("models.local.incomplete")
            : modelState(model).text
        }
      />
      {model.loading && (
        <>
          <span
            data-state-keep=""
            className="text-xs tabular-nums text-muted-foreground"
          >
            <LoadingElapsed id={model.id} bare />
          </span>
          <Progress
            indeterminate
            className="absolute inset-x-0 top-full mt-1"
            label={t("models.list.loadingAria", { name: modelLabel(model.id) })}
          />
        </>
      )}
    </div>
  );
}

/** One of the library's lists. */
export function ModelTable({
  label,
  heading,
  items,
  pinned,
  selected,
  onSelected,
  actions,
  freeGb,
}: {
  label: string;
  /** The list's title: in the table's toolbar, so that on a narrow screen it shares the line with "choose all". */
  heading: ReactNode;
  items: Model[];
  pinned: ReadonlySet<string>;
  selected: string[];
  onSelected: (ids: string[]) => void;
  /** The row's own buttons and menu. */
  actions: (m: Model) => ReactNode;
  freeGb?: number | null;
}) {
  return (
    <DataTable
      label={label}
      toolbar={heading}
      labels={tableLabels()}
      rows={items}
      rowId={(m) => m.id}
      rowLabel={(m) => modelLabel(m.id)}
      rowProps={(m) => ({ "data-model-row": m.id })}
      rowHeight={56}
      columnMenu={false}
      responsive
      // the page has one bar for the ticks of both lists (ModelBulkBar)
      bulkBar="none"
      selectable
      selected={selected}
      onSelectedChange={onSelected}
      columns={[
        {
          id: "model",
          header: t("models.list.col.model"),
          minWidth: 240,
          cell: (m) => (
            <div className="min-w-0">
              <div className="flex min-w-0 items-center gap-2">
                {/* truncate="id" leaves a long unbroken name pushing its cell wider: styles.css releases the name alone */}
                <ModelName id={m.id} link modalities className="wrap-name" />
                {pinned.has(m.id) && (
                  <Pin
                    size={12}
                    fill="currentColor"
                    className="shrink-0 text-muted-foreground"
                    role="img"
                    aria-label={t("models.list.pinned")}
                    data-testid="model-pinned"
                  />
                )}
              </div>
              {/* what there is to say stands under the name, not under the icon */}
              <div className="pl-10 empty:hidden [&>*]:mt-1">
                <FitHint
                  fit={
                    !m.loaded && !m.loading && freeGb !== undefined
                      ? fitVerdict(m.size_gb, freeGb)
                      : null
                  }
                />
                {m.disk?.problem && <DiskProblem text={m.disk.problem} />}
                <FishAudioNotice model={m} />
                <MemoryTakenNotice model={m} />
                {m.error && <LoadFailure raw={m.error} />}
              </div>
            </div>
          ),
        },
        {
          id: "state",
          header: t("models.list.col.state"),
          align: "center",
          width: 88,
          resizable: false,
          card: "none",
          cell: (m) => <State model={m} />,
        },
        {
          id: "size",
          header: t("models.list.col.size"),
          align: "right",
          width: 104,
          resizable: false,
          hideBelow: 560,
          card: "line",
          // a phone reads the state, the size and what it is doing in one line
          cardCell: (m) => (
            <span className="flex flex-wrap items-center gap-x-3 gap-y-1 pl-10 text-xs tabular-nums text-muted-foreground">
              <StatusIndicator status={modelState(m).status}>
                {modelState(m).text}
              </StatusIndicator>
              {m.loading && <LoadingElapsed id={m.id} />}
              <ModelSize gb={m.size_gb} />
              {m.loaded && <ModelActivityCell model={m} />}
              {m.loaded && <span>{retention(m)}</span>}
            </span>
          ),
          cell: (m) => (
            <span className="font-mono tabular-nums">
              <ModelSize gb={m.size_gb} />
            </span>
          ),
        },
        {
          id: "activity",
          header: t("models.list.col.activity"),
          width: 208,
          resizable: false,
          hideBelow: 760,
          card: "none",
          cell: (m) => <ModelActivityCell model={m} />,
        },
        {
          id: "keep",
          header: t("models.list.col.keep"),
          align: "right",
          width: 144,
          resizable: false,
          hideBelow: 960,
          card: "none",
          cell: (m) => (
            <span className="text-muted-foreground">{retention(m)}</span>
          ),
        },
        {
          id: "actions",
          header: (
            <span className="sr-only">{t("models.list.col.actions")}</span>
          ),
          label: t("models.list.col.actions"),
          align: "right",
          width: 88,
          resizable: false,
          card: "aside",
          cell: actions,
        },
      ]}
    />
  );
}
