import { IconButton } from "@yuhuanowo/yunui";
import { Reasoned } from "./Reasoned";
import { StatCard } from "@yuhuanowo/yunui/patterns";
import { SectionCard, GroupLabel } from "@yuhuanowo/yunui/patterns";
import { identityOf } from "./model-directory";
import { useEffect, useMemo, useRef, useState } from "react";
import { PageHead } from "./PageHead";
import { useFlip } from "./motion/flip";
import { has, t, tr } from "./i18n/index.ts";
import {
  Button,
  Card,
  confirm,
  Progress,
  IconTile,
  StateMessage,
} from "@yuhuanowo/yunui";
import {
  DashboardPage,
  DataTable,
  type DataTableColumn,
  type DataTableSort,
  SettingRow,
  sortRows,
} from "@yuhuanowo/yunui/patterns";
import {
  Database,
  Gauge,
  HardDrive,
  Info,
  Layers,
  MemoryStick,
  Trash2,
} from "lucide-react";
import type { Connection } from "./api";
import {
  clearableTier,
  clearCache,
  hitRate,
  type CacheEntry,
  type CacheTier,
  type ModelCache,
} from "./admin-cache-api";
import { useCache } from "./admin-hooks";
import { bytesText } from "./byte-format";
import { ByteValue } from "./ByteValue";
import { useSignals } from "./signals";
import { familyOfKind, shownKind } from "./model-activity";
import { useRouteAction } from "./useRouteAction";
import { tableLabels } from "./data-table-labels";
import { CacheLifecyclePanel } from "./CacheLifecyclePanel";
import { number, percent, relative } from "./i18n/format";
import { ModelInline } from "./ModelName";
import { IDBadge } from "@yuhuanowo/yunui/model";
import { UnavailableNotice, modelLabel, type Engine, TileGrid } from "./ui";

export function tierLabel(name: string): string {
  if (name === "ram") return t("cache.tier.ram");
  if (name === "warm") return t("cache.tier.warm");
  const m = /^ssd(\d*)$/.exec(name);
  if (m) return m[1] ? t("cache.tier.ssdN", { n: m[1] }) : t("cache.tier.ssd");
  return name;
}
const tierHelp = (name: string) =>
  name === "ram"
    ? t("cache.tier.ramHelp")
    : name === "warm"
      ? t("cache.tier.warmHelp")
      : t("cache.tier.ssdHelp");

const SHOWN = 15;
type ClearTarget = { model: string; tier: CacheTier };

function EntriesTable({
  entries,
  truncated,
}: {
  entries: CacheEntry[];
  truncated: boolean;
}) {
  const [all, setAll] = useState(false);
  const [sort, setSort] = useState<DataTableSort>({
    column: "bytes",
    direction: "desc",
  });
  const columns = entryColumns();
  // the whole set is ordered, then cut: a sort shows the largest of all, not of the ones on screen
  const sorted = sortRows(entries, columns, sort);
  const shown = all ? sorted : sorted.slice(0, SHOWN);
  const listRef = useRef<HTMLDivElement>(null);
  useFlip(listRef);
  return (
    // Entries come and go and re-sort as the cache fills: room for eight rows is kept, and rows glide.
    <div className="min-h-[10rem]" data-live-list="" ref={listRef}>
      <DataTable
        label={t("cache.entries.title")}
        columns={columns}
        rows={shown}
        rowId={(e) => `${e.tier}:${e.key}`}
        rowProps={(e) => ({
          "data-flip": `${e.tier}:${e.key}`,
          "data-testid": "cache-entry",
        })}
        sort={sort}
        onSortChange={setSort}
        manualSort
        columnMenu={false}
        labels={tableLabels()}
        emptyState={
          <StateMessage size="panel" title={t("cache.entries.none")} />
        }
        footer={
          entries.length ? (
            <p className="flex flex-wrap items-center gap-3 px-3 py-2 text-xs text-muted-foreground">
              <span>
                {t("cache.entries.shown", {
                  shown: shown.length,
                  total: entries.length,
                })}
                {truncated && ` ${t("cache.entries.truncated")}`}
              </span>
              {sorted.length > SHOWN && (
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => setAll((v) => !v)}
                >
                  {all ? t("cache.entries.less") : t("cache.entries.more")}
                </Button>
              )}
              <span>{t("cache.entries.noText")}</span>
            </p>
          ) : undefined
        }
      />
    </div>
  );
}

/** The largest cache entries: every column but the key as wide as its widest value. */
function entryColumns(): DataTableColumn<CacheEntry>[] {
  return [
    {
      id: "key",
      header: t("cache.entries.key"),
      resizable: false,
      minWidth: 72,
      cell: (e) => <IDBadge text={e.key} truncate />,
    },
    {
      id: "tier",
      sortable: true,
      sortValue: (e) => e.tier,
      header: t("cache.entries.tier"),
      width: "content",
      align: "center",
      hideBelow: 560,
      cell: (e) => (
        <span className="text-xs text-muted-foreground">
          {tierLabel(e.tier)}
        </span>
      ),
    },
    {
      id: "tokens",
      sortable: true,
      sortValue: (e) => e.tokens,
      header: t("cache.entries.tokens"),
      width: "content",
      align: "right",
      cell: (e) => number(e.tokens, 0),
    },
    {
      id: "bytes",
      sortable: true,
      sortValue: (e) => e.bytes,
      header: t("cache.entries.bytes"),
      width: "content",
      align: "right",
      cell: (e) => <ByteValue bytes={e.bytes} />,
    },
    {
      id: "hits",
      sortable: true,
      sortValue: (e) => e.hits,
      header: t("cache.entries.hits"),
      width: "content",
      align: "right",
      hideBelow: 560,
      cell: (e) => number(e.hits, 0),
    },
    {
      id: "lastHit",
      sortable: true,
      sortValue: (e) => e.lastHitAgeS,
      header: t("cache.entries.lastHit"),
      width: "content",
      align: "right",
      hideBelow: 560,
      cell: (e) => (
        <span className="text-muted-foreground">
          {e.lastHitAgeS == null ? "—" : relative(e.lastHitAgeS)}
        </span>
      ),
    },
  ];
}

/** One model's cache tiers, with the button that clears a tier. */
function tierColumns(
  model: ModelCache["model"],
  canClear: boolean,
  clearing: boolean,
  onClear: (target: ClearTarget) => void,
): DataTableColumn<ModelCache["tiers"][number]>[] {
  return [
    {
      id: "tier",
      header: t("cache.tiers.tier"),
      resizable: false,
      minWidth: 72,
      cell: (tier) => {
        const Icon =
          tier.name === "ram"
            ? MemoryStick
            : tier.name === "warm"
              ? Layers
              : HardDrive;
        return (
          <span
            title={tierHelp(tier.name)}
            className="flex w-0 min-w-full items-center gap-2.5"
          >
            {/* a phone keeps the room for the tier's name */}
            <span className="hidden sm:contents">
              <IconTile size={24} shape="circle">
                <Icon size={14} />
              </IconTile>
            </span>
            <span className="min-w-0 truncate font-medium">
              {tierLabel(tier.name)}
            </span>
            <span className="truncate text-xs text-muted-foreground max-sm:hidden">
              {tierHelp(tier.name)}
            </span>
          </span>
        );
      },
    },
    {
      id: "usage",
      header: t("cache.tiers.usage"),
      width: "content",
      align: "right",
      cell: (tier) => {
        const pct =
          tier.capBytes && tier.capBytes > 0 && tier.usedBytes != null
            ? Math.min(100, (tier.usedBytes / tier.capBytes) * 100)
            : null;
        return (
          <div className="relative ml-auto w-fit min-w-24 @min-[42rem]/page:min-w-28">
            <div>
              <ByteValue bytes={tier.usedBytes} />
              {tier.capBytes != null && tier.capBytes > 0 && (
                <span className="text-xs text-muted-foreground">
                  {" / "}
                  <ByteValue bytes={tier.capBytes} />
                </span>
              )}
            </div>
            {pct != null && (
              <Progress
                className="absolute left-0 right-0 top-full mt-1"
                value={pct}
                label={t("cache.tiers.usageAria", {
                  tier: tierLabel(tier.name),
                })}
              />
            )}
          </div>
        );
      },
    },
    {
      id: "entries",
      header: t("cache.tiers.entries"),
      width: "content",
      align: "right",
      hideBelow: 520,
      cell: (tier) => number(tier.entries, 0),
    },
    {
      id: "hits",
      header: t("cache.tiers.hits"),
      width: "content",
      align: "right",
      hideBelow: 520,
      cell: (tier) => number(tier.hits, 0),
    },
    {
      id: "clear",
      header: <span className="sr-only">{t("cache.clear.button")}</span>,
      label: t("cache.clear.button"),
      width: "content",
      align: "right",
      cell: (tier) => {
        const reason = !canClear
          ? t("cache.clear.offlineReason")
          : !clearableTier(tier.name)
            ? t("cache.clear.notAddressable")
            : clearing
              ? t("cache.clear.busyReason")
              : (tier.entries ?? 0) === 0
                ? t("cache.clear.emptyReason")
                : null;
        return (
          <Reasoned reason={reason}>
            <IconButton
              size="sm"
              tooltip={false}
              disabled={!!reason}
              label={`${t("cache.clear.button")} ${tierLabel(tier.name)}`}
              title={t("cache.clear.button")}
              onClick={() => onClear({ model, tier })}
              icon={<Trash2 size={14} />}
            />
          </Reasoned>
        );
      },
    },
  ];
}

function ModelCacheCard({
  cache,
  canClear,
  clearing,
  onClear,
}: {
  cache: ModelCache;
  canClear: boolean;
  clearing: boolean;
  onClear: (target: ClearTarget) => void;
}) {
  const rate = hitRate(cache);
  return (
    <section data-testid="cache-model">
      <GroupLabel
        as="h2"
        title={<ModelInline id={cache.model} />}
        description={
          // the id only where the title is not already it
          identityOf(cache.model).name === cache.model ? undefined : (
            <span className="font-mono">{cache.model}</span>
          )
        }
      />
      {cache.error ? (
        <StateMessage
          size="line"
          status="error"
          title={t("cache.modelError")}
        />
      ) : (
        <div className="space-y-6">
          <div>
            <DataTable
              label={t("cache.tiers.title")}
              columns={tierColumns(cache.model, canClear, clearing, onClear)}
              rows={cache.tiers}
              rowId={(tier) => tier.name}
              rowProps={(tier) => ({
                "data-testid": "cache-tier",
                "data-tier": tier.name,
              })}
              rowHeight={44}
              columnMenu={false}
              labels={tableLabels()}
            />
          </div>
          <p
            className="flex flex-wrap items-baseline gap-x-6 gap-y-1 text-sm tabular-nums"
            data-testid="cache-lookups"
          >
            <span>
              <span className="text-muted-foreground">
                {t("cache.lookups.hit")}{" "}
              </span>
              {number(cache.hit, 0)}
            </span>
            <span>
              <span className="text-muted-foreground">
                {t("cache.lookups.miss")}{" "}
              </span>
              {number(cache.miss, 0)}
            </span>
            <span>
              <span className="text-muted-foreground">
                {t("cache.lookups.rate")}{" "}
              </span>
              {rate == null ? "—" : percent(rate, 1)}
            </span>
          </p>
          <div className="space-y-2">
            <h3 className="text-ui font-medium">{t("cache.entries.title")}</h3>
            <EntriesTable entries={cache.entries} truncated={cache.truncated} />
          </div>
        </div>
      )}
    </section>
  );
}

export default function Cache({
  connection,
  engine,
}: {
  connection: Connection;
  engine: Engine;
}) {
  const online = engine.status != null;
  const polled = useCache(connection, online);
  // Loaded speech / image / rerank models decode nothing, so they have no prefix cache to list here.
  const noCache = (engine.status?.models ?? []).filter(
    (m) => m.loaded && familyOfKind(shownKind(m)) !== "text",
  );
  const ledger = useSignals().ledgerState;
  const [clearing, setClearing] = useState(false),
    [result, setResult] = useState<{
      bytes: number | null;
      tier: string;
    } | null>(null);
  const data = polled.data;

  // Palette verb `#/cache?action=clear[&model=id]`: open the confirm dialog for the first
  // clearable tier once the cache list has loaded (the intent itself fires only once).
  const [wantClear, setWantClear] = useState<string | null>(null);
  useRouteAction("cache", (action, q) => {
    if (action === "clear") setWantClear(q.get("model") ?? "");
  });
  useEffect(() => {
    if (wantClear == null || !online || !data) return;
    setWantClear(null);
    const pick = data.caches.find(
      (c) =>
        !c.error &&
        (wantClear === "" || c.model === wantClear) &&
        c.tiers.some((x) => clearableTier(x.name)),
    );
    const tier = pick?.tiers.find((x) => clearableTier(x.name));
    if (pick && tier) void askClear({ model: pick.model, tier });
  }, [wantClear, online, data]);

  /** Asks, then clears while the dialog shows it is busy; a refused clear stays in the dialog with the reason. */
  async function askClear(target: ClearTarget) {
    const tier = clearableTier(target.tier.name);
    if (!tier) return;
    await confirm({
      variant: "warning",
      title: t("cache.clear.title", { tier: tierLabel(target.tier.name) }),
      message: t("cache.clear.description", {
        model: target.model,
        entries: number(target.tier.entries, 0),
        size: bytesText(target.tier.usedBytes),
      }),
      confirmText: t("cache.clear.confirm"),
      cancelText: t("cache.clear.keep"),
      errorText: () => t("cache.clear.failed"),
      action: async () => {
        setClearing(true);
        setResult(null);
        try {
          const r = await clearCache(connection, {
            tier,
            model: target.model,
          });
          setResult({ bytes: r.freedBytes, tier: target.tier.name });
          polled.refresh();
        } finally {
          setClearing(false);
        }
      },
    });
  }

  const caches = data?.caches ?? [];
  const totalBytes = caches.reduce(
    (n, c) => n + c.tiers.reduce((m, x) => m + (x.usedBytes ?? 0), 0),
    0,
  );
  const hits = caches.reduce((n, c) => n + (c.hit ?? 0), 0),
    misses = caches.reduce((n, c) => n + (c.miss ?? 0), 0);
  const apcGb = ledger.data
    ? ledger.data.owners
        .filter((o) => o.kind.startsWith("apc") && o.gb != null)
        .reduce((n, o) => n + (o.gb as number), 0)
    : null;
  const share =
    apcGb != null && ledger.data?.total_gb
      ? apcGb / ledger.data.total_gb
      : null;

  const header = (
    <PageHead title={t("cache.title")} description={t("cache.description")} />
  );
  if (polled.unsupported)
    return (
      <DashboardPage data-testid="cache">
        {header}
        <UnavailableNotice
          data-testid="cache-unsupported"
          title={t("cache.unsupportedTitle")}
          description={t("cache.unsupportedDescription")}
        />
        <CacheLifecyclePanel connection={connection} enabled={online} />
      </DashboardPage>
    );

  return (
    <DashboardPage data-testid="cache">
      {header}
      {!data ? (
        <Card>
          {polled.error ? (
            <StateMessage
              size="panel"
              status="error"
              title={t("cache.loadError")}
              description={polled.error}
              onRetry={polled.refresh}
              retryLabel={t("models.table.retry")}
            />
          ) : (
            <StateMessage
              size="panel"
              status="loading"
              title={t("cache.loading")}
            />
          )}
        </Card>
      ) : !data.enabled ? (
        <Card data-testid="cache-disabled">
          <StateMessage
            size="panel"
            icon={<Database />}
            title={t("cache.disabledTitle")}
            description={t("cache.disabledDescription")}
          />
        </Card>
      ) : (
        <>
          <TileGrid data-stat-grid="">
            <StatCard
              compact
              wrapSubtext={2}
              className="h-full"
              icon={Database}
              label={t("cache.stat.total")}
              value={<ByteValue bytes={totalBytes} />}
            />
            <StatCard
              compact
              wrapSubtext={2}
              className="h-full"
              icon={Gauge}
              label={t("cache.stat.hitRate")}
              value={
                hits + misses > 0 ? percent(hits / (hits + misses), 1) : "—"
              }
              subtext={
                hits + misses > 0
                  ? t("cache.stat.lookups", { count: number(hits + misses, 0) })
                  : t("cache.stat.noLookups")
              }
            />
            <StatCard
              compact
              wrapSubtext={2}
              className="h-full"
              icon={MemoryStick}
              label={t("cache.stat.share")}
              value={share == null ? "—" : percent(share, 1)}
              subtext={
                share == null
                  ? t("cache.stat.shareUnknown")
                  : t("cache.stat.shareOf", { gb: number(apcGb, 1) })
              }
            />
            <StatCard
              compact
              wrapSubtext={2}
              className="h-full"
              icon={Layers}
              label={t("cache.stat.models")}
              value={number(caches.length, 0)}
            />
          </TileGrid>
          {result && (
            <p role="status" className="text-sm" data-testid="cache-cleared">
              {t("cache.clear.freed", {
                tier: tierLabel(result.tier),
                size: bytesText(result.bytes),
              })}
            </p>
          )}
          {caches.map((c) => (
            <ModelCacheCard
              key={c.model}
              cache={c}
              canClear={online}
              clearing={clearing}
              onClear={(target) => void askClear(target)}
            />
          ))}
          {noCache.some((m) => !caches.some((c) => c.model === m.id)) && (
            <SectionCard
              icon={<Info />}
              title={t("cache.noPrefix.title")}
              description={t("cache.noPrefix.description")}
              data-testid="cache-no-prefix"
            >
              <ul>
                {noCache
                  .filter((m) => !caches.some((c) => c.model === m.id))
                  .map((m) => {
                    const family = familyOfKind(shownKind(m));
                    return (
                      <li key={m.id} data-testid="cache-no-prefix-row">
                        <SettingRow
                          title={<ModelInline id={m.id} />}
                          stack
                          control={
                            <span className="text-sm text-muted-foreground">
                              {has(`cache.noPrefix.reason.${family}`)
                                ? tr(`cache.noPrefix.reason.${family}`)
                                : t("cache.noPrefix.reason.other")}
                            </span>
                          }
                        />
                      </li>
                    );
                  })}
              </ul>
            </SectionCard>
          )}
          <CacheLifecyclePanel connection={connection} enabled={online} />
          <p className="text-xs text-muted-foreground">
            <a className="underline underline-offset-2" href="#/models">
              {t("cache.toMemory")}
            </a>
          </p>
        </>
      )}
    </DashboardPage>
  );
}
