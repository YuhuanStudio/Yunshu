import { MemoryTakenNotice } from "./MemoryTakenNotice";
import { isCalm } from "./outage-view";
import { ModelFacts } from "./ModelFacts";
import {
  Disclosure,
  ModelCardRaw,
  ModelChips,
  ModelMemory,
  ModelPerformance,
  ModelRecent,
  Section,
} from "./ModelSections";
import { engineChips } from "./model-chips.ts";
import { parseProfile } from "./model-profile";
import { originalsIntroduction } from "./model-origin.ts";
import { ModelOrigin, useHubFacts } from "./ModelOrigin";
import { modelRows } from "./model-live";
import { useSignals } from "./signals";
import { familyOfKind, shownKind } from "./model-activity";
import { t } from "./i18n/index.ts";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Button, Card, EmptyState, Alert } from "@yuhuanowo/yunui";
import { IDBadge } from "@yuhuanowo/yunui/model";
import { ModelName } from "./ModelName";
import { LocalModelIcon } from "./ui";
import { identityOf, useModelDirectory } from "./model-directory";
import { DetailList, DetailRow } from "@yuhuanowo/yunui/patterns";
import {
  ArrowLeft,
  Box,
  ChevronDown,
  Gauge as GaugeIcon,
  Loader,
  Timer,
  TriangleAlert,
} from "lucide-react";
import { getModel, type Connection } from "./api";
import { ModelActions, type Perform } from "./ModelActions";
import { LoadFailure } from "./LoadFailure";
import { FitPanel, FitVerdict, useFit } from "./FitPanel";
import { PreparePanel } from "./PreparePanel";
import {
  EngineOptionsCard,
  ModelProfile,
  useEngineOptions,
} from "./ModelProfile";
import { LoadingElapsed } from "./loading-clock";
import { localFacts } from "./LocalInventory";
import type { LocalModel } from "./admin-models-api";
import { SectionCard, type Engine, type Model } from "./ui";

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

/** Yunxin's description block: clamped to three lines, "Show more" when it overflows, and the source disclaimer. */
function Description({
  text,
  original,
}: {
  text: string;
  /** The repository of the original model, when the text is its introduction. */
  original: string | null;
}) {
  const ref = useRef<HTMLParagraphElement>(null);
  const [expanded, setExpanded] = useState(false);
  const [clamped, setClamped] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el || expanded) return;
    setClamped(el.scrollHeight - el.clientHeight > 2);
  }, [text, expanded]);
  return (
    <div
      className="max-w-2xl text-[15px] text-muted-foreground"
      data-testid="model-description"
    >
      <p ref={ref} className={expanded ? "" : "line-clamp-3"}>
        {text}
      </p>
      {(clamped || expanded) && (
        <Button
          variant="ghost"
          size="sm"
          className="mt-1 h-auto px-1 text-primary"
          onClick={() => setExpanded((e) => !e)}
        >
          {expanded ? t("models.detail.showLess") : t("models.detail.showMore")}
          <ChevronDown
            size={14}
            className={`transition-transform ${expanded ? "rotate-180" : ""}`}
          />
        </Button>
      )}
      <p className="mt-1.5 text-xs text-muted-foreground">
        {original
          ? t("models.detail.descOriginal", { repo: original })
          : t("models.detail.descDisclaimer")}
      </p>
    </div>
  );
}

/** Yunxin's state banner (its suspended-supply banner), for a real condition only: loading or a load error. */
function Banner({
  tone,
  icon,
  children,
  role = "status",
}: {
  tone: "amber" | "red";
  icon: ReactNode;
  children: ReactNode;
  role?: "status" | "alert";
}) {
  return (
    <Alert
      className="mt-8"
      role={role}
      variant={tone === "amber" ? "warning" : "error"}
      icon={icon}
    >
      {children}
    </Alert>
  );
}

/**
 * Per-model page, composed as Yunxin's model-detail-view: one scrolling page. Header (icon, developer, name, id,
 * description, actions), then a main column of sections beside a sticky quick-facts column. Only facts the status
 * and model endpoints report; what is not measured says so.
 */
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
  freeGb,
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
  /** Free GB from the memory ledger; undefined when the server has no ledger. Informs the Load hint only. */
  freeGb?: number | null;
  /** Disk facts for this model from /models/local, when the server has them. */
  local?: LocalModel | null;
}) {
  useModelDirectory();
  const { recent } = useSignals();
  const liveRows = modelRows(recent.rows, id).length > 0;
  const model = engine.status?.models.find((m) => m.id === id);
  const fitState = useFit(
    connection,
    id,
    online && !!model && !model.loaded && !model.loading,
  );
  const options = useEngineOptions(connection, online);
  const hub = useHubFacts(connection, id, online);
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
    <Button size="sm" variant="ghost" className="-ml-2 mb-4" onClick={back}>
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
  // KV precision, expert streaming, drafters and the prefix cache describe a text decoder only.
  const textModel = familyOfKind(shownKind(model)) === "text";
  const identity = identityOf(model.id);
  const profile = card ? parseProfile(card) : null;
  // The README paragraph is the card's `yunshu.description`; the top-level `description` is OpenRouter's synthesized
  // "vlm, arch, params" string and must not be shown as a README summary.
  const own = (card as { yunshu?: { description?: unknown } } | null)?.yunshu
    ?.description;
  // the card was read before a first Hub lookup finished: its introduction comes with that answer
  const description =
    typeof own === "string" && own ? own : hub?.upstream.description;
  const chips = engineChips(profile, model.loaded);
  return (
    <>
      {backLink}
      <header className="space-y-4" data-testid="model-header">
        <div className="flex items-center gap-4">
          <span className="flex-none">
            <LocalModelIcon id={model.id} size={52} />
          </span>
          <div className="min-w-0 flex-1">
            {identity.developer && (
              <div className="mb-0.5 text-sm font-medium capitalize text-muted-foreground">
                {identity.developer}
              </div>
            )}
            <h1 className="heading-lg break-words leading-tight">
              {identity.name}
            </h1>
            <div className="mt-2">
              <IDBadge text={model.id} truncate={false} />
            </div>
          </div>
        </div>
        {description && (
          <Description
            text={description}
            original={
              description === own
                ? (profile?.descriptionFrom ??
                  originalsIntroduction(hub, description))
                : originalsIntroduction(hub, description)
            }
          />
        )}
        <ModelActions
          page
          model={model}
          connection={connection}
          online={online}
          busy={busy}
          perform={perform}
          test={test}
          requestUnload={requestUnload}
          freeGb={freeGb}
        />
      </header>
      {model && <MemoryTakenNotice model={model} />}
      {model.loading && (
        <Banner
          tone="amber"
          icon={<Loader size={16} className="animate-spin" />}
        >
          {t("models.detail.banner.loading")} <LoadingElapsed id={model.id} />
        </Banner>
      )}
      {model.error && (
        <Banner tone="red" role="alert" icon={<TriangleAlert size={16} />}>
          <LoadFailure raw={model.error} />
        </Banner>
      )}
      <div className="mt-8 grid grid-cols-1 items-start gap-6 lg:grid-cols-[1fr_300px] lg:gap-8">
        <div className="order-2 min-w-0 space-y-8 lg:order-1">
          {model.loaded || liveRows ? (
            <ModelPerformance
              model={model}
              layer={model.loaded ? profile?.serving?.layer : null}
            />
          ) : (
            <Section
              title={t("models.detail.perf.title")}
              hint={t("models.detail.live.emptyDescription")}
              data-testid="model-performance"
            >
              <Card>
                <EmptyState
                  size="inline"
                  icon={<Timer size={22} />}
                  title={t("models.detail.live.emptyTitle")}
                />
              </Card>
            </Section>
          )}
          {hub && (
            <ModelOrigin
              facts={hub}
              parameters={profile?.parameters ?? null}
              lookupTables={profile?.lookupTables ?? false}
              widths={
                profile?.widths.length
                  ? profile.widths
                  : profile?.quantBits
                    ? [profile.quantBits]
                    : []
              }
            />
          )}
          <ModelMemory model={model} totalGb={engine.status?.memory.total_gb}>
            <a
              className="text-sm underline underline-offset-2"
              href="#/diagnostics"
              data-testid="engine-memory-link"
            >
              {t("models.detail.memory.engineLink")}
            </a>
          </ModelMemory>
          <ModelRecent model={model} />
          <Section
            title={t("models.detail.caps.title")}
            hint={t("models.detail.caps.hint")}
            data-testid="model-capabilities"
          >
            <div className="space-y-3">
              <Card className="p-5">
                <ModelChips chips={chips} />
              </Card>
              {!model.loaded && !model.loading && !fitState.unsupported && (
                <SectionCard
                  icon={GaugeIcon}
                  title={t("models.fit.title")}
                  description={t("models.fit.description")}
                  data-testid="fit-card"
                >
                  {fitState.fit ? (
                    <div className="space-y-3">
                      <FitVerdict fit={fitState.fit} />
                      <FitPanel fit={fitState.fit} />
                    </div>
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
              <Disclosure
                label={t("models.detail.caps.planShow")}
                hideLabel={t("models.detail.caps.planHide")}
                data-testid="model-plan-disclosure"
              >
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
                <SamplingDefaults card={card} />
              </Disclosure>
            </div>
          </Section>
          <ModelCardRaw card={card} error={cardError} online={online} />
        </div>
        <ModelFacts
          model={model}
          card={card}
          originShown={!!hub}
          local={local}
          connection={connection}
          online={online}
          busy={busy}
          perform={perform}
        />
      </div>
    </>
  );
}
