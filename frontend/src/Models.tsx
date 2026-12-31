import { rowLabels } from "./copy-labels.ts";
import { MemoryTakenNotice } from "./MemoryTakenNotice";
import { lazyPart } from "./lazy-page";
import { isCalm } from "./outage-view";
import { PageHead } from "./PageHead";
import { FishAudioNotice } from "./FishAudioNotice";
import { ModelName } from "./ModelName";
import { useLoadCapabilities } from "./model-capabilities";
import { ModelModalities } from "./ModelModalities";
import { identityOf, useModelDirectory } from "./model-directory";
import { ModelActivityCell } from "./ModelsActivity";
import { kindLabel, shownKind } from "./model-activity";
import { memoryPairText } from "./byte-format";
import { FitHint } from "./FitHint";
import { LoadFailure } from "./LoadFailure";
import { fitVerdict, modelsFreeMemory } from "./memory-api";
import { has, loadPartMessages, t, tr } from "./i18n/index.ts";
import { unloadImpact } from "./model-impact";
import { DrainChoice } from "./DrainChoice";
import { Suspense, useEffect, useRef, useState } from "react";
import {
  Button,
  Card,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  EmptyState,
  Progress,
  SearchInput,
  SegmentedTray,
  Sheet,
  StatusIndicator,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
  Alert,
  confirm,
} from "@yuhuanowo/yunui";
import {
  Banner,
  DashboardPage,
  DetailList,
  DetailRow,
  GroupLabel,
  MetricBar,
} from "@yuhuanowo/yunui/patterns";
import {
  Box,
  Download,
  Columns2,
  LayoutGrid,
  Pin,
  PinOff,
  Power,
  RefreshCw,
  SlidersHorizontal,
  Square,
  Table2,
  Trash2,
} from "lucide-react";
import { loadModel, unloadModel, type Connection } from "./api";
import { useRouteAction } from "./useRouteAction";
import {
  elapsed,
  fixed,
  LocalModelIcon,
  isOnline,
  runsAlone,
  modelLabel,
  useMinWidth,
  useStoredChoice,
  type Engine,
  type Model,
  StaleStamp,
  SmallSelect,
} from "./ui";
import { ModelSize } from "./ModelSize";
import { ENTITY_CELL, NUM_CELL, TABLE_CLASS } from "./table-parts";
import { useSignals } from "./signals";
import { useDownloads, useLocalInventory } from "./admin-hooks";
import { isActive } from "./admin-models-api";
import { loadListed, rowOf } from "./local-models";
import { ByteValue } from "./ByteValue";
import { markLoading } from "./loading-clock";
import { ModelManagement } from "./ModelManagement";
import { ModelActions, type Perform } from "./ModelActions";
import { modelState, retention } from "./model-state";
import { ModelRowTools } from "./ModelRowTools";
import { ModelTable, type BulkAction } from "./ModelTable";
import { ModelBulkBar } from "./ModelBulkBar";
import { bulkPlan, eachOf } from "./model-bulk";
import { deleteModel } from "./management-api";
import {
  COMPARE_MAX,
  SORTS,
  sortModels,
  usePinnedModels,
  type Sort,
} from "./model-library";
import { StatusDot } from "./StatusDot";

// its sentences load with it, out of the entry chunk
const LeftOut = lazyPart(async () => {
  const [part] = await Promise.all([import("./LeftOut"), loadPartMessages()]);
  return part;
});
export type { Perform } from "./ModelActions";

/** A search matches the display name, the id or the developer, in any case. */
function matchesQuery(id: string, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  const i = identityOf(id);
  return [i.name, id, i.developer ?? "", i.family ?? ""].some((x) =>
    x.toLowerCase().includes(q),
  );
}
// The card grid is the second view: its code (YunUI's ModelCard) loads only for a person who chose it.
const ModelCards = lazyPart(() => import("./ModelCards"));
// The model page (charts, table, facts) loads only for a person who opens one, so the library route stays small.
const ModelDetail = lazyPart(() =>
  import("./ModelDetail").then((m) => ({ default: m.ModelDetail })),
);

// The comparison opens on the first tick, never on first paint: its code loads then.
const StarterModels = lazyPart(() => import("./StarterModels"));
const ModelBulkDialog = lazyPart(() =>
  import("./ModelBulkDialog").then((m) => ({ default: m.ModelBulkDialog })),
);
const ModelCompare = lazyPart(() =>
  import("./ModelCompare").then((m) => ({ default: m.ModelCompare })),
);

export function Models({
  engine,
  connection,
  perform,
  busy,
  test,
  selected,
  open,
}: {
  engine: Engine;
  connection: Connection;
  perform: Perform;
  busy: string | null;
  test: (id: string) => void;
  /** Model id from the route (#/models/<id>), or null for the list. */
  selected: string | null;
  open: (id: string | null) => void;
}) {
  useModelDirectory();
  const phone = !useMinWidth(640);
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [query, setQuery] = useState(""),
    [filter, setFilter] = useState("all"),
    [kind, setKind] = useState("all"),
    [view, setView] = useStoredChoice(
      "yunshu.console.models.view",
      ["table", "cards"] as const,
      "table",
    ),
    [sort, setSort] = useStoredChoice(
      "yunshu.console.models.sort",
      SORTS,
      "default" as Sort,
    ),
    [ticked, setTicked] = useState<string[]>([]),
    /** The ones side by side in the compare window; empty while it is shut. */
    [compared, setCompared] = useState<string[]>([]),
    [asking, setAsking] = useState<{
      kind: "unload" | "delete";
      models: Model[];
    } | null>(null),
    [unloading, setUnloading] = useState<Model | null>(null);
  const { pinned, toggle: togglePin } = usePinnedModels();
  const opener = useRef<HTMLButtonElement | null>(null);
  const online = isOnline(engine);
  const impact = unloadImpact(engine.status, unloading?.id ?? "");
  const interrupts = impact.rows.length + impact.unattributed > 0;
  useLoadCapabilities(
    connection,
    (engine.status?.models ?? []).map((m) => m.id).join("\n"),
    online,
  );
  const ledger = useSignals().ledgerState;
  const downloads = useDownloads(connection, online);
  const local = useLocalInventory(connection, online);
  const running = downloads.data?.jobs.filter(isActive).length ?? 0;
  const finishedCount =
    downloads.data?.jobs.filter((j) => j.state === "done").length ?? 0;
  const lastFinished = useRef(finishedCount);
  useEffect(() => {
    // a download finished: it registered itself, so show it in the library now
    if (finishedCount > lastFinished.current) {
      void engine.refresh();
      local.refresh();
    }
    lastFinished.current = finishedCount;
  }, [finishedCount]); // eslint-disable-line react-hooks/exhaustive-deps
  // One library: what the engine lists, and what is on the disk but not on its list yet.
  const known = engine.status?.models ?? [];
  const all: Model[] = [
    ...known,
    ...(local.data?.models ?? [])
      .filter(
        (m) => m.registeredAs == null && !known.some((k) => k.id === m.id),
      )
      .map(rowOf),
  ];
  const freeGb = ledger.data ? (ledger.data.free_gb ?? null) : undefined;
  const rows = sortModels(
    all.filter(
      (m) =>
        (filter === "all" || m.loaded || m.loading) &&
        (kind === "all" || m.kind === kind) &&
        matchesQuery(m.id, query),
    ),
    sort,
    pinned,
    modelLabel,
  );
  // a model that left the engine's list drops out of the comparison
  const comparedModels = compared
    .map((id) => all.find((m) => m.id === id))
    .filter((m): m is Model => !!m);
  const tools = (id: string) => (
    <ModelRowTools
      id={id}
      pinned={pinned.has(id)}
      selected={ticked.includes(id)}
      onPin={togglePin}
      onSelect={(x) =>
        setTicked((c) => (c.includes(x) ? c.filter((y) => y !== x) : [...c, x]))
      }
    />
  );
  const restore = (e: Event) => {
    if (opener.current?.isConnected) {
      e.preventDefault();
      opener.current.focus();
    }
  };
  const memTotal = engine.status?.memory.total_gb,
    memActive = engine.status?.memory.active_gb,
    memFree = modelsFreeMemory({
      ledgerFreeGb: ledger.data?.free_gb,
      totalGb: memTotal,
      activeGb: memActive,
    });
  const loadedRows = rows.filter((m) => m.loaded || m.loading);
  const restRows = rows.filter((m) => !m.loaded && !m.loading);
  const requestUnload = (model: Model, button: HTMLButtonElement) => {
    opener.current = button;
    setUnloading(model);
  };
  // Palette verbs `#/models?action=load|unload[&model=id]`: with a model id they act on it
  // (load runs, unload asks to confirm); without one they narrow the list so the user picks.
  const [intent, setIntent] = useState<{
    action: string;
    model: string;
  } | null>(null);
  useRouteAction("models", (action, q) => {
    if (action === "load" || action === "unload")
      setIntent({ action, model: q.get("model") ?? "" });
  });
  const statusModels = engine.status ? all : undefined;
  useEffect(() => {
    if (!intent || !online || !statusModels) return;
    setIntent(null);
    const target = intent.model
      ? statusModels.find((m) => m.id === intent.model)
      : undefined;
    if (
      target &&
      intent.action === "load" &&
      runsAlone(target) &&
      !target.loaded &&
      !target.loading
    ) {
      void perform(`load:${target.id}`, () => loadListed(connection, target));
    } else if (target && intent.action === "unload" && target.loaded) {
      setUnloading(target);
    } else {
      if (intent.action === "unload") setFilter("loaded");
      setQuery(intent.model);
      requestAnimationFrame(() =>
        document.getElementById("models-search")?.focus(),
      );
    }
  }, [intent, online, !!statusModels]); // eslint-disable-line react-hooks/exhaustive-deps
  const kinds = [...new Set(all.map((m) => m.kind))];
  // Ticked models are for doing something with them; comparing is one of those things.
  const chosen = rows.filter((m) => ticked.includes(m.id));
  // The engine refuses what lies in the Hugging Face cache and what it has not listed; anything else may be deleted.
  const deletable = (id: string) =>
    known.some((m) => m.id === id) &&
    !local.data?.models.some(
      (m) => m.registeredAs === id && m.source === "hf-cache",
    );
  const plan = bulkPlan(chosen, freeGb, deletable);
  const allPinned = chosen.length > 0 && chosen.every((m) => pinned.has(m.id));
  const names = (list: readonly Model[]) => (
    <ul className="m-0 mt-2 max-h-48 list-none space-y-1 overflow-y-auto p-0">
      {list.map((m) => (
        <li key={m.id} className="flex justify-between gap-3">
          <span className="min-w-0 truncate">{modelLabel(m.id)}</span>
          <span className="shrink-0 tabular-nums text-muted-foreground">
            <ModelSize gb={m.size_gb} />
          </span>
        </li>
      ))}
    </ul>
  );
  /** Runs one after another; what failed is said at the end and stays ticked. */
  const runBulk = (
    kind: "load" | "unload" | "delete",
    list: readonly Model[],
    act: (m: Model) => Promise<unknown>,
  ) => {
    if (kind === "load") markLoading(list[0].id, true);
    void perform(`${kind}:${list.map((m) => m.id).join(",")}`, async () => {
      const failed = await eachOf(list, act);
      setTicked(failed.map((f) => f.id));
      local.refresh();
      if (failed.length)
        throw new Error(
          t("models.bulk.failed", {
            done: list.length - failed.length,
            failed: failed.length,
            why: failed.map((f) => `${modelLabel(f.id)}: ${f.why}`).join("; "),
          }),
        );
    });
  };
  const count = (label: string, n: number) =>
    n > 0 && n < chosen.length ? `${label} (${n})` : label;
  const idle = online && !busy;
  const bulk: BulkAction[] = [
    {
      id: "load",
      label: count(t("models.actions.load"), plan.load.length),
      icon: <Power size={14} />,
      disabled: !idle || !plan.load.length,
      onSelect: async () => {
        const go =
          plan.shortGb === 0 ||
          (await confirm({
            title: t("models.bulk.tightTitle"),
            message: (
              <>
                {t("models.bulk.tight", { gb: fixed(plan.shortGb) })}
                {names(plan.load)}
              </>
            ),
            confirmText: t("models.fit.loadAnyway"),
            cancelText: t("models.manage.cancel"),
          }));
        if (go) runBulk("load", plan.load, (m) => loadListed(connection, m));
      },
    },
    {
      id: "unload",
      label: count(t("models.actions.unload"), plan.unload.length),
      icon: <Square size={14} />,
      disabled: !idle || !plan.unload.length,
      onSelect: () => setAsking({ kind: "unload", models: plan.unload }),
    },
    {
      id: "compare",
      label:
        chosen.length > COMPARE_MAX
          ? t("models.bulk.compareMax", { max: COMPARE_MAX })
          : t("models.bulk.compare"),
      icon: <Columns2 size={14} />,
      disabled: !plan.compare,
      onSelect: () => setCompared(chosen.map((m) => m.id)),
    },
    {
      id: "pin",
      label: allPinned ? t("models.list.unpin") : t("models.list.pin"),
      icon: allPinned ? <PinOff size={14} /> : <Pin size={14} />,
      onSelect: () =>
        chosen
          .filter((m) => pinned.has(m.id) === allPinned)
          .forEach((m) => togglePin(m.id)),
    },
    {
      id: "delete",
      label: count(t("models.manage.deleteModel"), plan.remove.length),
      icon: <Trash2 size={14} />,
      destructive: true,
      disabled: !idle || !plan.remove.length,
      onSelect: () => setAsking({ kind: "delete", models: plan.remove }),
    },
  ];
  const actions = (model: Model) => (
    <ModelActions
      compact
      model={model}
      connection={connection}
      online={online}
      busy={busy}
      perform={perform}
      test={test}
      requestUnload={requestUnload}
      freeGb={freeGb}
      deletable={deletable(model.id)}
      pin={{ on: pinned.has(model.id), toggle: () => togglePin(model.id) }}
    />
  );
  /** What is in memory, and what is not. Ticks reach over both, so what can be done with them stands once, above. */
  const group = (id: string, title: string, items: Model[]) => {
    const here = new Set(items.map((m) => m.id));
    const heading = (
      <GroupLabel
        as="h2"
        title={
          <span className="flex items-center gap-2">
            {title}
            <span className="tabular-nums text-muted-foreground">
              {items.length}
            </span>
          </span>
        }
      />
    );
    return (
      <div
        className="space-y-2 [&>:first-child]:mb-0"
        data-testid={`models-${id}`}
      >
        {view === "cards" && heading}
        {view === "cards" ? (
          <Suspense
            fallback={
              <div
                aria-hidden="true"
                className="h-28"
                data-testid="model-cards-loading"
              />
            }
          >
            <ModelCards items={items} open={open} tools={tools} />
          </Suspense>
        ) : (
          <ModelTable
            label={title}
            heading={heading}
            items={items}
            pinned={pinned}
            selected={ticked.filter((x) => here.has(x))}
            onSelected={(ids) =>
              setTicked((c) => [...c.filter((x) => !here.has(x)), ...ids])
            }
            actions={actions}
            freeGb={freeGb}
          />
        )}
      </div>
    );
  };
  const full = phone ? "w-full" : null;
  const activeFilters =
    (filter !== "all" ? 1 : 0) +
    (kind !== "all" ? 1 : 0) +
    (sort !== "default" ? 1 : 0);
  const filterControls = (
    <>
      <SmallSelect
        className={full ?? "w-full sm:w-40 sm:shrink-0"}
        aria-label={t("models.list.statusAria")}
        value={filter}
        onChange={setFilter}
        options={[
          { value: "all", label: t("models.list.filterAll") },
          { value: "loaded", label: t("models.list.filterLoaded") },
        ]}
      />
      <SmallSelect
        className={full ?? "w-full sm:w-44 sm:shrink-0"}
        aria-label={t("models.list.sort.aria")}
        value={sort}
        onChange={(v) => setSort(v as Sort)}
        // i18n-keys: models.list.sort.
        options={SORTS.map((k) => ({
          value: k,
          label: t(`models.list.sort.${k}`),
        }))}
      />
      {kinds.length > 1 && (
        <SmallSelect
          className={full ?? "w-full sm:w-40 sm:shrink-0"}
          aria-label={t("models.list.kindAria")}
          value={kind}
          onChange={setKind}
          options={[
            { value: "all", label: t("models.list.kindAll") },
            ...kinds.map((k) => ({
              value: k,
              label: kindLabel(k),
            })),
          ]}
        />
      )}
    </>
  );
  const viewTray = (
    <SegmentedTray
      fillOnPhone
      className="sm:shrink-0"
      value={view}
      onChange={(v) => setView(v as "table" | "cards")}
      options={[
        {
          value: "table",
          label: t("models.list.viewTable"),
          icon: Table2,
        },
        {
          value: "cards",
          label: t("models.list.viewCards"),
          icon: LayoutGrid,
        },
      ]}
    />
  );
  return (
    <DashboardPage data-testid="models">
      {selected ? (
        <Suspense
          fallback={
            <div
              aria-hidden="true"
              className="min-h-[70vh]"
              data-testid="model-detail-loading"
            />
          }
        >
          <ModelDetail
            id={selected}
            engine={engine}
            connection={connection}
            online={online}
            busy={busy}
            perform={perform}
            test={test}
            requestUnload={requestUnload}
            freeGb={freeGb}
            local={
              local.data?.models.find(
                (m) => m.registeredAs === selected || m.id === selected,
              ) ?? null
            }
            listed={all.find((m) => m.id === selected)}
          />
        </Suspense>
      ) : (
        <>
          <PageHead
            title={t("models.list.title")}
            description={t("models.list.description")}
            actions={[
              // the downloads page does this with progress, pause and cancel; an engine without it can only import
              ...(downloads.unsupported
                ? [
                    {
                      key: "import",
                      primary: true,
                      node: (
                        <ModelManagement
                          connection={connection}
                          disabled={!online || !!busy}
                          disabledReason={
                            !online
                              ? t("models.list.offlineReason")
                              : busy
                                ? t("models.list.busyReason")
                                : undefined
                          }
                          perform={perform}
                        />
                      ),
                      label: null,
                    },
                  ]
                : []),
              ...(downloads.unsupported
                ? []
                : [
                    {
                      key: "download",
                      primary: true,
                      icon: <Download size={14} />,
                      label: t("models.list.download"),
                      onSelect: () => {
                        location.hash = "/downloads";
                      },
                    },
                  ]),
              {
                key: "refresh",
                icon: <RefreshCw size={14} />,
                label: t("models.list.refresh"),
                onSelect: () => void engine.refresh(),
              },
            ]}
          />
          <div className="flex flex-wrap items-center gap-2 @min-[60rem]/page:flex-nowrap">
            <div className="min-w-0 flex-1 basis-48 [&>*]:w-full">
              <SearchInput
                size="sm"
                id="models-search"
                className="w-full"
                aria-label={t("models.list.searchAria")}
                value={query}
                onChange={setQuery}
                placeholder={t("models.list.searchPlaceholder")}
              />
            </div>
            {phone ? (
              <>
                <Button
                  variant="secondary"
                  data-testid="models-filters"
                  aria-haspopup="dialog"
                  onClick={() => setFiltersOpen(true)}
                >
                  <SlidersHorizontal size={14} />
                  {t("models.list.filters")}
                  {activeFilters > 0 && (
                    <span className="tabular-nums text-muted-foreground">
                      {activeFilters}
                    </span>
                  )}
                </Button>
                <Sheet
                  open={filtersOpen}
                  onClose={() => setFiltersOpen(false)}
                  title={t("models.list.filters")}
                  closeLabel={t("shell.nav.close")}
                >
                  <div className="flex flex-col gap-3">
                    {filterControls}
                    {viewTray}
                  </div>
                </Sheet>
              </>
            ) : (
              <>
                {filterControls}
                {viewTray}
              </>
            )}
          </div>
          {running > 0 && (
            <div data-testid="downloads-running">
              <Banner
                icon={<Download size={14} />}
                title={t("models.list.downloading", { count: running })}
                actions={
                  <Button asChild size="sm" variant="ghost">
                    <a href="#/downloads">{t("models.list.viewDownloads")}</a>
                  </Button>
                }
              />
            </div>
          )}
          {engine.status && <StaleStamp engine={engine} />}
          {memTotal != null && memTotal > 0 && (
            <Card>
              <div
                data-testid="memory-summary"
                className="flex flex-col items-stretch gap-2 px-4 py-3 sm:flex-row sm:items-center sm:gap-x-6"
              >
                <MetricBar
                  className="w-full min-w-0 sm:flex-1"
                  icon={false}
                  label={t("models.list.memoryUsage")}
                  value={memoryPairText(memActive ?? 0, memTotal)}
                  valueWidth={15}
                  percentage={((memActive ?? 0) / memTotal) * 100}
                />
                <p
                  className="text-left text-xs tabular-nums text-muted-foreground sm:w-48 sm:shrink-0 sm:text-right"
                  data-testid="memory-free"
                  data-source={memFree.source}
                  title={
                    memFree.source === "system"
                      ? t("models.list.freeTip")
                      : t("models.list.freeTipMetal")
                  }
                >
                  {t(
                    memFree.source === "system"
                      ? "models.list.memorySummary"
                      : "models.list.memorySummaryMetal",
                    {
                      loaded: loadedRows.filter((m) => m.loaded && !m.loading)
                        .length,
                      free: fixed(memFree.gb),
                    },
                  )}
                </p>
              </div>
            </Card>
          )}
          {engine.status && !engine.status.models.some(runsAlone) && (
            <StarterModels connection={connection} />
          )}
          {!rows.length ? (
            <Card>
              <div className="p-2">
                <EmptyState
                  size="inline"
                  icon={<Box size={22} />}
                  title={
                    engine.status
                      ? t("models.list.emptyTitle")
                      : t("models.detail.waitingTitle")
                  }
                  description={
                    engine.status
                      ? t("models.list.emptyDescription")
                      : isCalm(engine.outage.kind)
                        ? t("models.detail.waitingCalm")
                        : t("models.detail.waitingDescription")
                  }
                />
              </div>
            </Card>
          ) : (
            <>
              {loadedRows.length > 0 &&
                group("loaded", t("models.list.groupLoaded"), loadedRows)}
              {restRows.length > 0 &&
                group("rest", t("models.list.groupAvailable"), restRows)}
            </>
          )}
          {asking && (
            <Suspense fallback={null}>
              <ModelBulkDialog
                kind={asking.kind}
                models={asking.models}
                connection={connection}
                status={engine.status}
                onClose={() => setAsking(null)}
                onGo={() =>
                  asking.kind === "unload"
                    ? runBulk("unload", asking.models, (m) =>
                        unloadModel(connection, m.id),
                      )
                    : runBulk("delete", asking.models, (m) =>
                        deleteModel(connection, m.id),
                      )
                }
              />
            </Suspense>
          )}
          {comparedModels.length > 1 && (
            <Suspense fallback={null}>
              <ModelCompare
                models={comparedModels}
                onRemove={(id) => setCompared((c) => c.filter((x) => x !== id))}
                onClose={() => setCompared([])}
              />
            </Suspense>
          )}
          {filter === "all" && local.data?.freeBytes != null && (
            <p className="text-xs text-muted-foreground">
              {t("models.local.free")}{" "}
              <ByteValue bytes={local.data.freeBytes} />
            </p>
          )}
          {filter === "all" && (
            <Suspense fallback={null}>
              <LeftOut rows={engine.status?.left_out} />
            </Suspense>
          )}
          <p className="text-xs text-muted-foreground">
            {t("models.list.note")}
          </p>
          {chosen.length > 0 && (
            <ModelBulkBar
              ids={chosen.map((m) => m.id)}
              actions={bulk}
              clear={() => setTicked([])}
              total={rows.length}
              all={() => setTicked(rows.map((m) => m.id))}
              phone={phone}
            />
          )}
        </>
      )}
      <Dialog
        open={!!unloading}
        onOpenChange={(open) => {
          if (!open) setUnloading(null);
        }}
      >
        <DialogContent
          closeLabel={t("models.unload.close")}
          onCloseAutoFocus={restore}
        >
          <DialogTitle>{t("models.unload.title")}</DialogTitle>
          <DialogDescription>
            {t("models.unload.description", { id: unloading?.id ?? "" })}
          </DialogDescription>
          <div
            role="group"
            aria-label={t("models.unload.impact.aria")}
            data-testid="unload-impact"
            data-count={impact.rows.length}
            className="mt-4 text-sm"
          >
            {impact.rows.length === 0 && impact.unattributed === 0 ? (
              <p className="text-muted-foreground">
                {t("models.unload.impact.none")}
              </p>
            ) : (
              <Alert variant="warning">
                {impact.rows.length > 0 && (
                  <>
                    <p>
                      {t("models.unload.impact.some", {
                        n: impact.rows.length,
                      })}
                    </p>
                    <DetailList className="mt-2">
                      {impact.rows.slice(0, 5).map((row) => (
                        <DetailRow
                          key={row.request_id}
                          label={row.request_id}
                          value={t("models.unload.impact.row", {
                            phase: has(`overview.phase.${row.phase}`)
                              ? tr(`overview.phase.${row.phase}`)
                              : String(row.phase),
                            elapsed: elapsed(row.elapsed_s),
                          })}
                          labels={rowLabels()}
                        />
                      ))}
                    </DetailList>
                  </>
                )}
                {impact.unattributed > 0 && (
                  <p>
                    {t("models.unload.impact.unattributed", {
                      n: impact.unattributed,
                    })}
                  </p>
                )}
              </Alert>
            )}
          </div>
          <div className="mt-4 flex flex-wrap items-center justify-end gap-2">
            <Button
              size="sm"
              variant="ghost"
              onClick={() => setUnloading(null)}
            >
              {t("models.unload.keep")}
            </Button>
            {(() => {
              const unload = () => {
                const m = unloading;
                setUnloading(null);
                if (m)
                  void perform(`unload:${m.id}`, () =>
                    unloadModel(connection, m.id),
                  );
              };
              return unloading ? (
                <DrainChoice
                  key={unloading.id}
                  connection={connection}
                  ids={[unloading.id]}
                  running={impact.rows.length}
                  idleLabel={
                    impact.unattributed
                      ? t("models.unload.confirmInterrupt")
                      : t("models.unload.confirm")
                  }
                  waitLabel={t("models.drain.unloadAfter")}
                  interruptLabel={t("models.unload.confirmInterrupt")}
                  onReady={unload}
                />
              ) : null;
            })()}
          </div>
        </DialogContent>
      </Dialog>
    </DashboardPage>
  );
}
