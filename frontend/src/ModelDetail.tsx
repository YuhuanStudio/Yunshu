import { StableHeight } from "./StableHeight";
import { isCalm } from "./outage-view";
import { ModelLive } from "./ModelLive";
import { modelRows } from "./model-live";
import { ModelFacts } from "./ModelFacts";
import { useSignals } from "./signals";
import { familyOfKind, shownKind } from "./model-activity";
import { t } from "./i18n/index.ts";
import { useEffect, useState } from "react";
import {
  Button,
  Card,
  EmptyState,
  Gauge,
  SegmentedBar,
  StatusIndicator,
  NavTabs,
} from "@yuhuanowo/yunui";
import { ModelName } from "./ModelName";
import { CodeBlock } from "./LazyCodeBlock";
import { DetailList, DetailRow } from "@yuhuanowo/yunui/patterns";
import {
  ArrowLeft,
  Box,
  FileJson,
  Gauge as GaugeIcon,
  MemoryStick,
  Timer,
} from "lucide-react";
import { getModel, type Connection } from "./api";
import { ModelSize } from "./ModelSize";
import { MemoryLedgerView } from "./MemoryLedger";
import type { LedgerState } from "./memory-api";
import { ModelActions, type Perform } from "./ModelActions";
import { FitPanel, useFit } from "./FitPanel";
import { PreparePanel } from "./PreparePanel";
import {
  EngineOptionsCard,
  ModelProfile,
  useEngineOptions,
} from "./ModelProfile";
import { LoadingElapsed } from "./loading-clock";
import { localFacts } from "./LocalInventory";
import type { LocalModel } from "./admin-models-api";
import { SectionCard, elapsed, number, type Engine, type Model } from "./ui";

export const modelState = (model: Model) =>
  model.error
    ? ({ status: "busy", text: t("models.state.failed") } as const)
    : model.loading
      ? ({ status: "away", text: t("models.state.loading") } as const)
      : model.loaded
        ? ({ status: "online", text: t("models.state.loaded") } as const)
        : ({ status: "neutral", text: t("models.state.notLoaded") } as const);

export const retention = (model: Model) =>
  !model.loaded
    ? "—"
    : model.pinned
      ? t("models.retention.pinned")
      : model.expires_in_s != null
        ? t("models.retention.releaseIn", { time: elapsed(model.expires_in_s) })
        : model.keep_alive_s != null
          ? t("models.retention.idleRelease", {
              time: elapsed(model.keep_alive_s),
            })
          : t("models.retention.serverDefault");

type SamplingSet = Record<string, { value: number; source: string }>;

/** Read-only: the sampling a request without sampling parameters gets, per mode. */
function SamplingDefaults({ card }: { card: unknown }) {
  const sd = (
    card as { yunshu?: { sampling_defaults?: Record<string, unknown> } }
  )?.yunshu?.sampling_defaults;
  const sets = (["thinking", "non_thinking"] as const).map(
    (m) => [m, sd?.[m] as SamplingSet | undefined] as const,
  );
  if (!card || !sd || !sets.some(([, v]) => v && v.temperature)) return null;
  const fields = ["temperature", "top_p", "top_k", "presence_penalty"];
  return (
    <SectionCard
      icon={GaugeIcon}
      title={t("models.detail.sampling.title")}
      description={t("models.detail.sampling.description")}
      data-testid="sampling-defaults"
    >
      <p className="mb-3 text-sm text-muted-foreground">
        {t("models.detail.sampling.defaultMode", {
          mode: String(sd.default_mode ?? ""),
        })}
      </p>
      <div className="grid gap-4 sm:grid-cols-2">
        {sets.map(([mode, v]) =>
          v ? (
            <div key={mode} data-testid={`sampling-${mode}`}>
              <p className="mb-1 text-sm font-medium">
                {t(
                  mode === "thinking"
                    ? "models.detail.sampling.thinking"
                    : "models.detail.sampling.nonThinking",
                )}
              </p>
              <DetailList ariaLabel={mode}>
                {fields.map((f) =>
                  v[f] ? (
                    <DetailRow
                      key={f}
                      label={f}
                      value={`${v[f].value} · ${v[f].source}`}
                    />
                  ) : null,
                )}
              </DetailList>
            </div>
          ) : null,
        )}
      </div>
    </SectionCard>
  );
}

/** Per-model page: only facts the status and model endpoints report. */
export function ModelDetail({
  id,
  engine,
  connection,
  online,
  busy,
  perform,
  test,
  requestUnload,
  back,
  ledger,
  local,
}: {
  id: string;
  engine: Engine;
  connection: Connection;
  online: boolean;
  busy: string | null;
  perform: Perform;
  test: (id: string) => void;
  requestUnload: (model: Model, button: HTMLButtonElement) => void;
  back: () => void;
  ledger?: LedgerState;
  /** Disk facts for this model from /models/local, when the server has them. */
  local?: LocalModel | null;
}) {
  const model = engine.status?.models.find((m) => m.id === id);
  const fitState = useFit(
    connection,
    id,
    online && !!model && !model.loaded && !model.loading,
  );
  const options = useEngineOptions(connection, online);
  const { recent } = useSignals();
  const liveRows = modelRows(recent.rows, id).length > 0;
  const [tab, setTab] = useState(model?.loaded ? "live" : "capabilities");
  const [card, setCard] = useState<unknown>(null),
    [cardError, setCardError] = useState("");
  useEffect(() => {
    if (!online) return;
    const controller = new AbortController();
    setCard(null);
    setCardError("");
    getModel(connection, id)
      .then((value) => {
        if (!controller.signal.aborted) setCard(value);
      })
      .catch((e) => {
        if (!controller.signal.aborted)
          setCardError(e instanceof Error ? e.message : String(e));
      });
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, id, online]);
  const backLink = (
    <Button size="sm" variant="ghost" className="-ml-2" onClick={back}>
      <ArrowLeft size={14} />
      {t("models.detail.back")}
    </Button>
  );
  if (!model)
    return (
      <>
        {backLink}
        <ModelName id={id} size="header" as="h1" />
        <Card>
          <EmptyState
            icon={<Box size={25} />}
            title={
              engine.status
                ? t("models.detail.missingTitle")
                : t("models.detail.waitingTitle")
            }
            description={
              engine.status
                ? t("models.detail.missingDescription")
                : isCalm(engine.outage.kind)
                  ? t("models.detail.waitingCalm")
                  : t("models.detail.waitingDescription")
            }
          />
        </Card>
      </>
    );
  const state = modelState(model);
  // KV precision, expert streaming, drafters and the prefix cache describe a text decoder only.
  const textModel = familyOfKind(shownKind(model)) === "text";
  const total = engine.status?.memory.total_gb,
    active = engine.status?.memory.active_gb;
  const share =
    model.size_gb && total
      ? Math.min(100, (model.size_gb / total) * 100)
      : null;
  const memorySegments =
    model.loaded && model.size_gb && total && active != null
      ? [
          {
            value: Math.min(model.size_gb, active),
            tone: "accent" as const,
            label: t("models.detail.weights"),
          },
          {
            value: Math.max(0, active - model.size_gb),
            tone: "neutral" as const,
            label: t("models.detail.otherActive"),
          },
        ]
      : null;
  return (
    <>
      <header className="space-y-4" data-testid="model-header">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {backLink}
          <div className="flex flex-wrap items-center gap-2">
            <ModelActions
              model={model}
              connection={connection}
              online={online}
              busy={busy}
              perform={perform}
              test={test}
              requestUnload={requestUnload}
              freeGb={ledger ? (ledger.data?.free_gb ?? undefined) : undefined}
            />
          </div>
        </div>
        <ModelName id={model.id} size="header" as="h1" modalities />
        <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-muted-foreground">
          <StatusIndicator status={state.status}>{state.text}</StatusIndicator>
          {model.loading && <LoadingElapsed id={model.id} />}
          {local && !local.complete && (
            <span className="text-warning">{t("models.local.incomplete")}</span>
          )}
        </p>
      </header>
      {model.error && (
        <p role="alert" className="text-sm text-error">
          {model.error}
        </p>
      )}
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_300px]">
        <StableHeight watch={tab} className="min-w-0">
          <NavTabs
            ariaLabel={t("models.detail.tab.aria")}
            activeKey={tab}
            onChange={setTab}
            tabs={[
              { key: "live", label: t("models.detail.tab.live") },
              { key: "memory", label: t("models.detail.tab.memory") },
              {
                key: "capabilities",
                label: t("models.detail.tab.capabilities"),
              },
              { key: "card", label: t("models.detail.tab.card") },
            ]}
          />
          {tab === "live" && (
            <div className="mt-6 space-y-6">
              {(model.loaded || liveRows) && <ModelLive model={model} />}
              {!model.loaded && !liveRows && (
                <Card>
                  <EmptyState
                    size="inline"
                    icon={<Timer size={22} />}
                    title={t("models.detail.live.emptyTitle")}
                    description={t("models.detail.live.emptyDescription")}
                  />
                </Card>
              )}
            </div>
          )}
          {tab === "memory" && (
            <div className="mt-6 space-y-6">
              <SectionCard
                icon={MemoryStick}
                title={t("models.detail.memory.title")}
                description={
                  model.loaded
                    ? t("models.detail.memory.loadedDescription")
                    : t("models.detail.memory.unloadedDescription")
                }
              >
                {share == null ? (
                  <p className="text-sm text-muted-foreground">
                    {t("models.detail.memory.unknown")}
                  </p>
                ) : (
                  <div className="flex flex-wrap items-center gap-6">
                    <Gauge
                      value={share}
                      size={96}
                      thickness={8}
                      tone={share > 85 ? "warning" : "accent"}
                      label={
                        <span className="text-base font-semibold">{`${number(share, 0)}%`}</span>
                      }
                      ariaLabel={t("models.detail.memory.gaugeAria", {
                        percent: number(share, 0),
                      })}
                    />
                    <div className="min-w-0 flex-1 space-y-3">
                      <p className="text-sm tabular-nums">
                        <ModelSize gb={model.size_gb} />
                        <span className="text-muted-foreground">
                          {" "}
                          {t("models.detail.memory.ofTotal", {
                            total: number(total, 0),
                          })}
                        </span>
                      </p>
                      {memorySegments && (
                        <SegmentedBar
                          segments={memorySegments}
                          total={total}
                          legend
                          height={8}
                          formatValue={(v) => `${number(v)} GB`}
                          label={t("models.detail.memory.barLabel")}
                        />
                      )}
                    </div>
                  </div>
                )}
              </SectionCard>
              <SectionCard
                icon={MemoryStick}
                title={t("models.detail.holders.title")}
                description={t("models.detail.holders.description")}
              >
                {ledger?.unsupported ? (
                  <p
                    className="text-sm text-muted-foreground"
                    data-testid="memory-ledger-unsupported"
                  >
                    {t("models.detail.holders.unsupported")}
                  </p>
                ) : ledger?.data ? (
                  <MemoryLedgerView data={ledger.data} />
                ) : (
                  <p role="status" className="text-sm text-muted-foreground">
                    {ledger?.error
                      ? t("models.detail.holders.error", {
                          error: ledger.error,
                        })
                      : t("models.detail.holders.loading")}
                  </p>
                )}
              </SectionCard>
            </div>
          )}
          {tab === "capabilities" && (
            <div className="mt-6 space-y-6">
              <ModelProfile
                card={card}
                cardError={cardError}
                loaded={model.loaded}
                fit={fitState.fit}
                sizeGb={model.size_gb ?? null}
                options={options}
                textModel={textModel}
              />
              {textModel && <EngineOptionsCard options={options} />}
              {!model.loaded && !model.loading && !fitState.unsupported && (
                <SectionCard
                  icon={GaugeIcon}
                  title={t("models.fit.title")}
                  description={t("models.fit.description")}
                  data-testid="fit-card"
                >
                  {fitState.fit ? (
                    <FitPanel fit={fitState.fit} />
                  ) : (
                    <p role="status" className="text-sm text-muted-foreground">
                      {fitState.error
                        ? t("models.fit.error")
                        : t("models.fit.checking")}
                    </p>
                  )}
                </SectionCard>
              )}
              <PreparePanel
                connection={connection}
                modelId={model.id}
                online={online}
                loaded={model.loaded}
              />
              <SamplingDefaults card={card} />
            </div>
          )}
          {tab === "card" && (
            <div className="mt-6 space-y-6">
              <SectionCard
                icon={FileJson}
                title={t("models.detail.card.title")}
                description={t("models.detail.card.description")}
              >
                {cardError ? (
                  <p role="alert" className="text-sm text-error">
                    {cardError}
                  </p>
                ) : card ? (
                  <CodeBlock language="json">
                    {JSON.stringify(card, null, 2)}
                  </CodeBlock>
                ) : (
                  <p role="status" className="text-sm text-muted-foreground">
                    {online
                      ? t("models.detail.card.loading")
                      : t("models.detail.card.offline")}
                  </p>
                )}
              </SectionCard>
            </div>
          )}
        </StableHeight>
        <ModelFacts
          model={model}
          card={card}
          local={local}
          connection={connection}
          online={online}
          busy={busy}
          perform={perform}
          textModel={textModel}
        />
      </div>
    </>
  );
}
