import type { ReactNode } from "react";
import { Badge, Button, Card, CustomSelect } from "@yuhuanowo/yunui";
import { ByteValue } from "./ByteValue";
import { loadModel, warmupModel, type Connection } from "./api";
import type { LocalModel } from "./admin-models-api";
import { has, t, tr } from "./i18n/index.ts";
import { identityOf, modalitiesOf } from "./model-directory";
import { parseMemory, shownKind } from "./model-activity";
import { parseProfile, type Profile } from "./model-profile";
import type { Perform } from "./ModelActions";
import { ModelSize } from "./ModelSize";
import { elapsed, number, type Model } from "./ui";

const KEEP = ["5m", "15m", "1h", "-1"] as const;

const heading =
  "text-xs font-medium uppercase tracking-wide text-muted-foreground";

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-3 text-sm">
      <dt className="shrink-0 text-muted-foreground">{label}</dt>
      <dd className="min-w-0 text-right font-medium">{children}</dd>
    </div>
  );
}

const modalityLabel = (m: string) =>
  has(`models.modality.${m}`) ? tr(`models.modality.${m}`) : m;

/** 27_000_000_000 -> "27B". */
const paramsText = (n: number): string =>
  n >= 1e9
    ? `${number(n / 1e9, n >= 1e10 ? 0 : 1)}B`
    : `${number(n / 1e6, 0)}M`;

/** What the engine runs for a loaded text model, as short tags. */
function engagedTags(p: Profile | null): string[] {
  const s = p?.serving;
  if (!s) return [];
  const tags: string[] = [];
  if (s.layer) tags.push(s.layer);
  if (s.drafter?.inUse)
    tags.push(t("models.detail.facts.drafter", { kind: s.drafter.kind ?? "" }));
  if (p?.prefixCache?.supported) tags.push(t("models.detail.facts.prefix"));
  if (s.expertStreaming?.active) tags.push(t("models.detail.facts.streaming"));
  return tags;
}

/**
 * The model page's quick-facts column (Yunxin's model-detail-view rhythm: a compact card of label / value rows with
 * small section headings, sticky beside the tabs). It holds what the header line does not say: type, developer, size,
 * context, keep-alive and what is engaged. State stays in the header; the entity (icon, name, id) is not repeated.
 */
export function ModelFacts({
  model,
  card,
  local,
  connection,
  online,
  busy,
  perform,
  textModel,
}: {
  model: Model;
  card: unknown;
  local?: LocalModel | null;
  connection: Connection;
  online: boolean;
  busy: string | null;
  perform: Perform;
  textModel: boolean;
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
  const tags = model.loaded && textModel ? engagedTags(profile) : [];
  const keepValue =
    model.keep_alive_s != null ? keepKey(model.keep_alive_s) : "";
  return (
    <aside
      className="order-first space-y-4 lg:order-none lg:sticky lg:top-20 lg:self-start"
      data-testid="model-facts"
    >
      <Card className="space-y-4 p-5">
        <h2 className={heading}>{t("models.detail.facts.title")}</h2>
        <dl className="space-y-3">
          <Fact label={t("models.detail.facts.type")}>
            {has(`models.kind.${kind}`) ? tr(`models.kind.${kind}`) : kind}
          </Fact>
          {identity.developer && (
            <Fact label={t("models.detail.facts.developer")}>
              {identity.developer}
            </Fact>
          )}
          {params && (
            <Fact label={t("models.detail.facts.parameters")}>{params}</Fact>
          )}
          {bits != null && (
            <Fact label={t("models.detail.facts.quant")}>
              {t("models.local.quant", { bits })}
            </Fact>
          )}
          {context != null && (
            <Fact label={t("models.detail.facts.context")}>
              <span className="tabular-nums">
                {t("models.local.context", { tokens: number(context, 0) })}
              </span>
            </Fact>
          )}
          <Fact label={t("models.detail.facts.disk")}>
            {local?.sizeBytes != null ? (
              <ByteValue bytes={local.sizeBytes} />
            ) : model.size_gb != null && model.size_gb > 0 ? (
              <ByteValue bytes={model.size_gb * 2 ** 30} />
            ) : (
              <ModelSize gb={model.size_gb} />
            )}
          </Fact>
          {memory?.totalBytes != null && (
            <Fact label={t("models.detail.facts.memory")}>
              <ByteValue bytes={memory.totalBytes} />
            </Fact>
          )}
          {local && (
            <Fact label={t("models.detail.facts.files")}>
              <span className={local.complete ? "" : "text-warning"}>
                {local.complete
                  ? t("models.local.complete")
                  : t("models.local.incomplete")}
              </span>
            </Fact>
          )}
          {model.loaded && model.idle_s != null && (
            <Fact label={t("models.detail.facts.idle")}>
              <span className="tabular-nums">{elapsed(model.idle_s)}</span>
            </Fact>
          )}
        </dl>
        {model.loaded && (
          <div className="space-y-2 border-t border-border/60 pt-3">
            <h3 className={heading}>{t("models.detail.facts.keep")}</h3>
            {model.pinned ? (
              <>
                <p className="text-sm font-medium">
                  {t("models.retention.pinned")}
                </p>
                <Button
                  variant="secondary"
                  size="sm"
                  className="w-full"
                  disabled={!online || !!busy}
                  onClick={() =>
                    void perform(`unpin:${model.id}`, () =>
                      loadModel(connection, model.id, { pin: false }),
                    )
                  }
                >
                  {t("models.detail.facts.unpin")}
                </Button>
              </>
            ) : (
              <>
                <CustomSelect
                  className="w-full"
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
                <Button
                  variant="secondary"
                  size="sm"
                  className="w-full"
                  disabled={!online || !!busy}
                  onClick={() =>
                    void perform(`pin:${model.id}`, () =>
                      loadModel(connection, model.id, { pin: true }),
                    )
                  }
                >
                  {t("models.detail.facts.pin")}
                </Button>
                {model.expires_in_s != null && (
                  <p className="text-xs text-muted-foreground">
                    {t("models.retention.releaseIn", {
                      time: elapsed(model.expires_in_s),
                    })}
                  </p>
                )}
              </>
            )}
          </div>
        )}
        {(inputs.length > 0 || outputs.length > 0) && (
          <div className="space-y-2 border-t border-border/60 pt-3">
            <h3 className={heading}>{t("models.detail.facts.modalities")}</h3>
            <dl
              className="grid grid-cols-[3rem_minmax(0,1fr)] items-start gap-x-2 gap-y-2"
              aria-label={t("models.detail.facts.modalities")}
            >
              {(
                [
                  ["in", inputs, "secondary"],
                  ["out", outputs, "info"],
                ] as const
              ).map(([dir, list, variant]) =>
                list.length ? (
                  <div key={dir} className="contents">
                    <dt className="pt-0.5 text-xs text-muted-foreground">
                      {t(`models.detail.facts.${dir}`)}
                    </dt>
                    <dd className="flex flex-wrap gap-1.5">
                      {list.map((m) => (
                        <Badge key={m} variant={variant}>
                          {modalityLabel(m)}
                        </Badge>
                      ))}
                    </dd>
                  </div>
                ) : null,
              )}
            </dl>
          </div>
        )}
        {tags.length > 0 && (
          <div className="space-y-2 border-t border-border/60 pt-3">
            <h3 className={heading}>{t("models.detail.facts.engaged")}</h3>
            <div className="flex flex-wrap gap-1.5">
              {tags.map((tag) => (
                <Badge key={tag} variant="secondary">
                  {tag}
                </Badge>
              ))}
            </div>
          </div>
        )}
      </Card>
    </aside>
  );
}

/** The select value for a model's keep-alive seconds: the nearest preset, or "" for an unusual value. */
function keepKey(s: number): string {
  if (s < 0) return "-1";
  return s === 300 ? "5m" : s === 900 ? "15m" : s === 3600 ? "1h" : "";
}
