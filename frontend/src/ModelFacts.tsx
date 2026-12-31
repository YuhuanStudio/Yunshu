import type { ReactNode } from "react";
import {
  Badge,
  CustomSelect,
  StatusIndicator,
  Card,
  Field,
} from "@yuhuanowo/yunui";
import {
  CapabilityBadge,
  DetailList,
  DetailRow,
} from "@yuhuanowo/yunui/patterns";
import {
  AudioLines,
  Braces,
  Brain,
  Eye,
  FileText,
  Image as ImageIcon,
  ScanText,
  Search,
  Tags,
  Volume2,
  Wrench,
  type LucideIcon,
} from "lucide-react";
import { ByteValue } from "./ByteValue";
import { yunuiCapabilities } from "./model-capabilities";
import { warmupModel, type Connection } from "./api";
import type { LocalModel } from "./admin-models-api";
import { has, t, tr } from "./i18n/index.ts";
import { identityOf, modalitiesOf } from "./model-directory";
import { kindLabel, parseMemory, shownKind } from "./model-activity";
import { parseProfile } from "./model-profile";
import { modelState } from "./model-state";
import type { Perform } from "./ModelActions";
import { ModelSize } from "./ModelSize";
import { elapsed, number, type Model } from "./ui";

const KEEP = ["5m", "15m", "1h", "-1"] as const;

// Yunxin's quick-facts heading.
const heading = "text-xs text-muted-foreground font-medium";

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return <DetailRow label={label} mono={false} value={children} />;
}

const modalityLabel = (m: string) =>
  has(`models.modality.${m}`) ? tr(`models.modality.${m}`) : m;

/** 27_000_000_000 -> "27B". */
const paramsText = (n: number): string =>
  n >= 1e9
    ? `${number(n / 1e9, n >= 1e10 ? 0 : 1)}B`
    : `${number(n / 1e6, 0)}M`;

const CAP_ICON: Record<string, LucideIcon> = {
  vision: Eye,
  audio: AudioLines,
  tools: Wrench,
  thinking: Brain,
  structured_output: Braces,
  embedding: Tags,
  rerank: Search,
  classify: Tags,
  transcription: AudioLines,
  speech: Volume2,
  image_generation: ImageIcon,
  ocr: ScanText,
  decision: FileText,
};

/** The capability tags the model card carries, in Yunxin's order (vision, tools, reasoning, ...). */
export function capabilityTags(card: unknown): string[] {
  // The card's flat tags live in its `yunshu` block (the top level is the OpenAI / OpenRouter shape).
  const c = card as {
    yunshu?: { capability_tags?: unknown };
    capability_tags?: unknown;
  } | null;
  const tags = c?.yunshu?.capability_tags ?? c?.capability_tags;
  return Array.isArray(tags)
    ? Object.keys(CAP_ICON).filter((k) => tags.includes(k))
    : [];
}

/**
 * The model page's quick-facts column, as Yunxin's model-detail-view "quick facts" card: a small muted title,
 * label-left / mono-value-right rows, then Modalities (In chips -> Out chips) and Capabilities (icon chips).
 * Engaged optimizations are the page's Capabilities section; pin / warm up / unload are in the header.
 */
export function ModelFacts({
  model,
  card,
  local,
  connection,
  online,
  busy,
  perform,
}: {
  model: Model;
  card: unknown;
  local?: LocalModel | null;
  connection: Connection;
  online: boolean;
  busy: string | null;
  perform: Perform;
}) {
  const identity = identityOf(model.id);
  const profile = card ? parseProfile(card) : null;
  const kind = shownKind(model);
  const { inputs, outputs } = modalitiesOf(identity);
  const params =
    local?.parameters ??
    (profile?.parameters ? paramsText(profile.parameters) : null);
  const bits = local?.quantBits ?? profile?.quantBits ?? null;
  const context = local?.contextLength ?? profile?.contextLength ?? null;
  const memory = model.loaded ? parseMemory(model) : null;
  // a model the engine has not listed has no card: the disk inventory carries the same tags
  const caps = capabilityTags(card ?? { capability_tags: local?.capabilities });
  const state = modelState(model);
  const keepValue =
    model.keep_alive_s != null ? keepKey(model.keep_alive_s) : "";
  return (
    <aside
      className="order-1 space-y-4 lg:order-2 lg:sticky lg:top-20"
      data-testid="model-facts"
    >
      {/* a gap, not space-y: DetailList clears the margin that would keep the next block off it */}
      <Card>
        <div className="flex flex-col gap-4 p-5">
          <h2 className={heading}>{t("models.detail.facts.title")}</h2>
          <DetailList ariaLabel={t("models.detail.facts.title")}>
            <Fact label={t("models.detail.facts.state")}>
              <StatusIndicator status={state.status}>
                {state.text}
              </StatusIndicator>
            </Fact>
            <Fact label={t("models.detail.facts.type")}>{kindLabel(kind)}</Fact>
            {params && (
              <Fact label={t("models.detail.facts.parameters")}>
                <span className="font-mono">{params}</span>
              </Fact>
            )}
            {bits != null && (
              <Fact label={t("models.detail.facts.quant")}>
                <span className="font-mono">
                  {t("models.detail.facts.bits", { bits })}
                </span>
              </Fact>
            )}
            {context != null && (
              <Fact label={t("models.detail.facts.context")}>
                <span className="font-mono tabular-nums">
                  {number(context, 0)}
                </span>
              </Fact>
            )}
            <Fact label={t("models.detail.facts.disk")}>
              <span className="font-mono">
                {local?.sizeBytes != null ? (
                  <ByteValue bytes={local.sizeBytes} />
                ) : model.size_gb != null && model.size_gb > 0 ? (
                  <ByteValue bytes={model.size_gb * 2 ** 30} />
                ) : (
                  <ModelSize gb={model.size_gb} />
                )}
              </span>
            </Fact>
            {memory?.totalBytes != null && (
              <Fact label={t("models.detail.facts.memory")}>
                <span className="font-mono">
                  <ByteValue bytes={memory.totalBytes} />
                </span>
              </Fact>
            )}
            {local && (
              <Fact label={t("models.detail.facts.files")}>
                <span className={local.complete ? "" : "text-warning"}>
                  {local.complete
                    ? t("models.detail.facts.complete")
                    : t("models.detail.facts.incomplete")}
                </span>
              </Fact>
            )}
            {model.loaded && model.idle_s != null && (
              <Fact label={t("models.detail.facts.idle")}>
                <span className="font-mono tabular-nums">
                  {elapsed(model.idle_s)}
                </span>
              </Fact>
            )}
            {model.loaded && model.pinned && (
              <Fact label={t("models.detail.facts.keep")}>
                {t("models.retention.pinned")}
              </Fact>
            )}
          </DetailList>
          {model.loaded && !model.pinned && (
            <Field label={t("models.detail.facts.keep")}>
              <CustomSelect
                aria-label={t("models.detail.facts.keepAria")}
                value={keepValue}
                placeholder={t("models.retention.serverDefault")}
                disabled={!online || !!busy}
                onChange={(v) =>
                  void perform(`warmup:${model.id}`, () =>
                    warmupModel(connection, {
                      model: model.id,
                      keep_alive: v === "-1" ? -1 : v,
                      max_tokens: 1,
                    }),
                  )
                }
                options={KEEP.map((k) => ({
                  value: k,
                  label: t(`models.lease.${k === "-1" ? "forever" : k}`),
                }))}
              />
            </Field>
          )}
          {model.loaded && !model.pinned && model.expires_in_s != null && (
            <p className="text-xs text-muted-foreground">
              {t("models.retention.releaseIn", {
                time: elapsed(model.expires_in_s),
              })}
            </p>
          )}
          {(inputs.length > 0 || outputs.length > 0) && (
            <div className="pt-1">
              <h3 className={`${heading} mb-2`}>
                {t("models.detail.facts.modalities")}
              </h3>
              <div className="flex flex-wrap items-center gap-1.5">
                <span
                  className="contents"
                  role="group"
                  aria-label={t("models.detail.facts.in")}
                >
                  {inputs.map((m) => (
                    <Badge key={`in-${m}`} variant="secondary">
                      {modalityLabel(m)}
                    </Badge>
                  ))}
                </span>
                <span className="text-sm text-muted-foreground" aria-hidden>
                  →
                </span>
                <span
                  className="contents"
                  role="group"
                  aria-label={t("models.detail.facts.out")}
                >
                  {outputs.map((m) => (
                    <Badge key={`out-${m}`} variant="secondary">
                      {modalityLabel(m)}
                    </Badge>
                  ))}
                </span>
              </div>
            </div>
          )}
          {caps.length > 0 && (
            <div className="pt-1">
              <h3 className={`${heading} mb-2`}>
                {t("models.detail.facts.capabilities")}
              </h3>
              <div className="flex flex-wrap gap-1.5">
                {caps.map((c) => {
                  const [key] = yunuiCapabilities([c]);
                  const Icon = CAP_ICON[c];
                  return key ? (
                    <CapabilityBadge key={c} capability={key} />
                  ) : (
                    <Badge
                      key={c}
                      icon={<Icon className="text-muted-foreground" />}
                    >
                      {tr(`models.detail.cap.${c}`)}
                    </Badge>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </Card>
    </aside>
  );
}

/** The select value for a model's keep-alive seconds: the nearest preset, or "" for an unusual value. */
function keepKey(s: number): string {
  if (s < 0) return "-1";
  return s === 300 ? "5m" : s === 900 ? "15m" : s === 3600 ? "1h" : "";
}
