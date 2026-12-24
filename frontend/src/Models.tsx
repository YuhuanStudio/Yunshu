import { MemoryTakenNotice } from "./MemoryTakenNotice";
import { lazyPart } from "./lazy-page";
import { isCalm } from "./outage-view";
import { PageHead } from "./PageHead";
import { FishAudioNotice } from "./FishAudioNotice";
import { ModelName } from "./ModelName";
import { ModelModalities } from "./ModelModalities";
import { identityOf, useModelDirectory } from "./model-directory";
import { ModelActivityCell } from "./ModelsActivity";
import { shownKind } from "./model-activity";
import { gbTotalText } from "./byte-format";
import { fitVerdict, modelsFreeMemory } from "./memory-api";
import { has, t, tr } from "./i18n/index.ts";
import { unloadImpact } from "./model-impact";
import { DrainChoice } from "./DrainChoice";
import { Suspense, useEffect, useRef, useState } from "react";
import {
  Button,
  Card,
  CustomSelect,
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
} from "@yuhuanowo/yunui";
import { DashboardPage, SectionRow } from "@yuhuanowo/yunui/patterns";
import {
  Box,
  Download,
  LayoutGrid,
  RefreshCw,
  SlidersHorizontal,
  Table2,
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
} from "./ui";
import { ModelSize } from "./ModelSize";
import { ENTITY_CELL, NUM_CELL, TABLE_CLASS } from "./table-parts";
import { useSignals } from "./signals";
import { useDownloads, useLocalInventory } from "./admin-hooks";
import { isActive } from "./admin-models-api";
import { LocalInventory } from "./LocalInventory";
import { LoadingElapsed } from "./loading-clock";
import { ModelManagement } from "./ModelManagement";
import { ModelActions, type Perform } from "./ModelActions";
import { modelState, retention } from "./model-state";
import { ModelRowTools } from "./ModelRowTools";
import {
  SORTS,
  sortModels,
  toggleCompare,
  usePinnedModels,
  type Sort,
} from "./model-library";
import { StatusDot } from "./StatusDot";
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
    [compared, setCompared] = useState<string[]>([]),
    [unloading, setUnloading] = useState<Model | null>(null);
  const { pinned, toggle: togglePin } = usePinnedModels();
  const opener = useRef<HTMLButtonElement | null>(null);
  const online = isOnline(engine);
  const impact = unloadImpact(engine.status, unloading?.id ?? "");
  const interrupts = impact.rows.length + impact.unattributed > 0;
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
  const unregistered = (local.data?.models ?? []).filter(
    (m) => m.registeredAs == null && matchesQuery(m.id, query),
  );
  const freeGb = ledger.data ? (ledger.data.free_gb ?? null) : undefined;
  const rows = sortModels(
    (engine.status?.models ?? []).filter(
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
    .map((id) => engine.status?.models.find((m) => m.id === id))
    .filter((m): m is Model => !!m);
  const tools = (id: string) => (
    <ModelRowTools
      id={id}
      pinned={pinned.has(id)}
      compared={compared.includes(id)}
      onPin={togglePin}
      onCompare={(x) => setCompared((c) => toggleCompare(c, x))}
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
  const loadedRows = rows.filter((m) => m.loaded || m.loading),
    availableRows = rows.filter((m) => !m.loaded && !m.loading);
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
  const statusModels = engine.status?.models;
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
      void perform(`load:${target.id}`, () => loadModel(connection, target.id));
    } else if (target && intent.action === "unload" && target.loaded) {
      setUnloading(target);
    } else {
      if (intent.action === "unload") setFilter("loaded");
      setQuery(intent.model);
      requestAnimationFrame(() =>
        document.getElementById("models-search")?.focus(),
      );
    }
  }, [intent, online, statusModels]); // eslint-disable-line react-hooks/exhaustive-deps
  const kinds = [...new Set((engine.status?.models ?? []).map((m) => m.kind))];
  const group = (title: string, items: Model[]) =>
    view === "cards" ? (
      <div className="space-y-3">
        <SectionRow
          title={
            <span className="flex items-center gap-2">
              {title}
              <span className="text-muted-foreground tabular-nums">
                {items.length}
              </span>
            </span>
          }
        />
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
      </div>
    ) : (
      <div className="space-y-3">
        <SectionRow
          title={
            <span className="flex items-center gap-2">
              {title}
              <span className="text-muted-foreground tabular-nums">
                {items.length}
              </span>
            </span>
          }
        />
        <div className="space-y-2 md:hidden" data-testid="model-rows-mobile">
          {items.map((model) => {
            const state = modelState(model);
            return (
              <Card key={model.id} className="space-y-3 p-4">
                <div className="flex min-w-0 items-start gap-3">
                  <div className="min-w-0 flex-1">
                    <ModelName id={model.id} link modalities />
                    <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs tabular-nums text-muted-foreground">
                      <StatusIndicator status={state.status}>
                        <span className="text-foreground">{state.text}</span>
                      </StatusIndicator>
                      {model.loading && <LoadingElapsed id={model.id} />}
                      <span>{shownKind(model)}</span>
                      <span>
                        <ModelSize gb={model.size_gb} />
                      </span>
                      <span>{retention(model)}</span>
                    </div>
                    <FishAudioNotice model={model} />
                    <MemoryTakenNotice model={model} />
                    {model.loaded && <ModelActivityCell model={model} />}
                    {model.error && (
                      <p className="mt-1 break-words text-xs text-error">
                        {model.error}
                      </p>
                    )}
                  </div>
                  {tools(model.id)}
                </div>
                <ModelActions
                  model={model}
                  connection={connection}
                  online={online}
                  busy={busy}
                  perform={perform}
                  test={test}
                  requestUnload={requestUnload}
                  freeGb={freeGb}
                />
              </Card>
            );
          })}
        </div>
        <Card className="hidden overflow-hidden md:block">
          <Table
            scrollLabel={title}
            className={`table-auto min-w-[640px] ${TABLE_CLASS}`}
          >
            <Thead>
              <Tr>
                <Th className={ENTITY_CELL}>{t("models.list.col.model")}</Th>
                <Th className="text-center w-[1%] whitespace-nowrap">
                  {t("models.list.col.state")}
                </Th>
                <Th
                  align="right"
                  className="hidden xl:table-cell w-[1%] whitespace-nowrap"
                >
                  {t("models.list.col.size")}
                </Th>
                <Th className="w-[1%] whitespace-nowrap">
                  {t("models.list.col.activity")}
                </Th>
                <Th
                  align="right"
                  className="hidden min-[1400px]:table-cell w-[1%] whitespace-nowrap"
                >
                  {t("models.list.col.keep")}
                </Th>
                <Th className="w-[1%] whitespace-nowrap">
                  <span className="sr-only">
                    {t("models.list.col.actions")}
                  </span>
                </Th>
              </Tr>
            </Thead>
            <Tbody>
              {items.map((model) => {
                const fit =
                  !model.loaded && !model.loading && freeGb !== undefined
                    ? fitVerdict(model.size_gb, freeGb)
                    : null;
                return (
                  <Tr key={model.id} data-model-row={model.id}>
                    <Td
                      label={t("models.list.col.model")}
                      className={ENTITY_CELL}
                    >
                      <div className="flex items-center gap-2.5">
                        {tools(model.id)}
                        <div className="min-w-0 flex-1">
                          <ModelName
                            id={model.id}
                            link
                            modalities
                            className="wrap-name"
                          />
                          {!model.loaded && !model.loading && fit && (
                            <span
                              data-testid={
                                fit.verdict !== "unknown"
                                  ? "fit-hint"
                                  : undefined
                              }
                              data-verdict={
                                fit.verdict !== "unknown"
                                  ? fit.verdict
                                  : undefined
                              }
                              className={`mt-0.5 block break-words text-xs ${fit.verdict === "no" ? "text-error" : "text-muted-foreground"}`}
                            >
                              {fit.verdict !== "unknown" ? fit.text : ""}
                            </span>
                          )}
                          <FishAudioNotice model={model} />
                          <MemoryTakenNotice model={model} />
                          {model.error && (
                            <p
                              className="mt-1 text-xs text-error [overflow-wrap:anywhere]"
                              title={model.error}
                            >
                              {model.error}
                            </p>
                          )}
                        </div>
                      </div>
                    </Td>
                    <Td
                      label={t("models.list.col.state")}
                      className="whitespace-nowrap text-center"
                      data-state-cell=""
                    >
                      {/* The cell is the state dot only (the word rides on its aria-label and tooltip); while loading, the
                        elapsed time sits on the same line and the bar hangs under it without adding height. */}
                      <div className="relative flex w-full items-center justify-center gap-1.5">
                        <StatusDot
                          tone={
                            model.error
                              ? "failed"
                              : model.loading
                                ? "prefill"
                                : model.loaded
                                  ? "done"
                                  : "queued"
                          }
                          label={
                            model.loading
                              ? t("models.state.loading")
                              : model.error
                                ? t("models.state.failed")
                                : model.loaded
                                  ? t("models.state.loaded")
                                  : t("models.state.notLoaded")
                          }
                        />
                        {model.loading && (
                          <span
                            data-state-keep=""
                            className="tabular-nums text-xs text-muted-foreground"
                          >
                            <LoadingElapsed id={model.id} bare />
                          </span>
                        )}
                        {model.loading && (
                          <Progress
                            indeterminate
                            className="absolute inset-x-0 top-full mt-1 h-1"
                            label={t("models.list.loadingAria", {
                              name: modelLabel(model.id),
                            })}
                          />
                        )}
                      </div>
                    </Td>
                    <Td
                      label={t("models.list.col.size")}
                      className={`hidden xl:table-cell ${NUM_CELL}`}
                    >
                      {/* a table cell ignores min-width: the box inside keeps the column as wide as "11.2 GB" at its widest, so a size that appears or goes away does not move its neighbours */}
                      <span className="inline-block min-w-[3.75rem] text-right">
                        <ModelSize gb={model.size_gb} />
                      </span>
                    </Td>
                    <Td label={t("models.list.col.activity")}>
                      <ModelActivityCell model={model} />
                    </Td>
                    <Td
                      label={t("models.list.col.keep")}
                      className={`hidden min-[1400px]:table-cell ${NUM_CELL} text-muted-foreground`}
                    >
                      {retention(model)}
                    </Td>
                    <Td className="w-px whitespace-nowrap pl-1 text-right">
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
                      />
                    </Td>
                  </Tr>
                );
              })}
            </Tbody>
          </Table>
        </Card>
      </div>
    );
  const full = phone ? "w-full" : null;
  const activeFilters =
    (filter !== "all" ? 1 : 0) +
    (kind !== "all" ? 1 : 0) +
    (sort !== "default" ? 1 : 0);
  const filterControls = (
    <>
      <CustomSelect
        className={full ?? "w-full sm:w-40 sm:shrink-0"}
        aria-label={t("models.list.statusAria")}
        value={filter}
        onChange={setFilter}
        options={[
          { value: "all", label: t("models.list.filterAll") },
          { value: "loaded", label: t("models.list.filterLoaded") },
        ]}
      />
      <CustomSelect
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
        <CustomSelect
          className={full ?? "w-full sm:w-40 sm:shrink-0"}
          aria-label={t("models.list.kindAria")}
          value={kind}
          onChange={setKind}
          options={[
            { value: "all", label: t("models.list.kindAll") },
            ...kinds.map((k) => ({
              value: k,
              label: has(`models.kind.${k}`) ? tr(`models.kind.${k}`) : k,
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
            back={() => open(null)}
            freeGb={freeGb}
            local={
              local.data?.models.find((m) => m.registeredAs === selected) ??
              null
            }
          />
        </Suspense>
      ) : (
        <>
          <PageHead
            title={t("models.list.title")}
            description={t("models.list.description")}
            actions={[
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
              ...(downloads.unsupported
                ? []
                : [
                    {
                      key: "download",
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
          <Card className="flex flex-wrap items-center gap-3 p-3 xl:flex-nowrap">
            <div className="min-w-0 flex-1 basis-48 [&>*]:w-full">
              <SearchInput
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
          </Card>
          {comparedModels.length > 0 && (
            <Suspense fallback={null}>
              <ModelCompare
                models={comparedModels}
                onRemove={(id) => setCompared((c) => c.filter((x) => x !== id))}
                onClear={() => setCompared([])}
              />
            </Suspense>
          )}
          {running > 0 && (
            <Card
              className="flex flex-wrap items-center gap-3 px-5 py-3 text-sm"
              data-testid="downloads-running"
            >
              <Download size={14} className="text-muted-foreground" />
              <span>{t("models.list.downloading", { count: running })}</span>
              <a
                className="ml-auto text-sm underline underline-offset-2"
                href="#/downloads"
              >
                {t("models.list.viewDownloads")}
              </a>
            </Card>
          )}
          {engine.status && <StaleStamp engine={engine} />}
          {memTotal != null && memTotal > 0 && (
            <Card
              className="flex flex-col items-stretch gap-3 px-5 py-4 sm:flex-row sm:flex-wrap sm:items-center sm:gap-x-6"
              data-testid="memory-summary"
            >
              <div className="min-w-0 text-left sm:min-w-32">
                <p className="text-xs text-muted-foreground">
                  {t("models.list.memoryUsage")}
                </p>
                <p className="mt-1 text-2xl font-semibold tabular-nums">
                  {fixed(memActive)}
                  <span className="ml-1 text-xs font-normal text-muted-foreground">
                    / {memTotal != null ? gbTotalText(memTotal) : "—"} GB
                  </span>
                </p>
              </div>
              <Progress
                className="h-1.5 w-full sm:min-w-40 sm:flex-1"
                value={Math.max(
                  0,
                  Math.min(100, ((memActive ?? 0) / memTotal) * 100),
                )}
                label={t("models.list.memoryUsage")}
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
            </Card>
          )}
          {engine.status && !engine.status.models.some(runsAlone) && (
            <StarterModels connection={connection} />
          )}
          {!rows.length && !unregistered.length ? (
            <Card className="p-2">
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
            </Card>
          ) : (
            <>
              {loadedRows.length > 0 &&
                group(t("models.list.groupLoaded"), loadedRows)}
              {filter === "all" &&
                availableRows.length > 0 &&
                group(t("models.list.groupAvailable"), availableRows)}
            </>
          )}
          {filter === "all" && unregistered.length > 0 && (
            <LocalInventory
              items={unregistered}
              connection={connection}
              online={online}
              busy={busy}
              perform={perform}
              freeBytes={local.data?.freeBytes ?? null}
            />
          )}
          <p className="text-xs text-muted-foreground">
            {t("models.list.note")}
          </p>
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
            className="space-y-2 text-sm"
          >
            {impact.rows.length === 0 && impact.unattributed === 0 ? (
              <p className="text-muted-foreground">
                {t("models.unload.impact.none")}
              </p>
            ) : (
              <>
                {impact.rows.length > 0 && (
                  <>
                    <p>
                      {t("models.unload.impact.some", {
                        n: impact.rows.length,
                      })}
                    </p>
                    <ul className="space-y-1 text-xs text-muted-foreground">
                      {impact.rows.slice(0, 5).map((row) => (
                        <li key={row.request_id} className="flex gap-2">
                          <span className="font-mono">{row.request_id}</span>
                          <span>
                            {t("models.unload.impact.row", {
                              phase: has(`overview.phase.${row.phase}`)
                                ? tr(`overview.phase.${row.phase}`)
                                : String(row.phase),
                              elapsed: elapsed(row.elapsed_s),
                            })}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </>
                )}
                {impact.unattributed > 0 && (
                  <p className="text-xs text-muted-foreground">
                    {t("models.unload.impact.unattributed", {
                      n: impact.unattributed,
                    })}
                  </p>
                )}
                <p className="text-xs text-muted-foreground">
                  {t("models.unload.impact.hint")}
                </p>
              </>
            )}
          </div>
          <div className="mt-4 flex flex-wrap items-center justify-end gap-2">
            <Button variant="secondary" onClick={() => setUnloading(null)}>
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
