import { SectionCard } from "@yuhuanowo/yunui/patterns";
import { useSignals } from "./signals.tsx";
import { AdminKeyButton } from "./AdminKeyButton";
import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { tierText } from "./model-tier";
import { useEffect, useState, type ReactNode } from "react";
import { Alert, Badge, Skeleton, StateMessage } from "@yuhuanowo/yunui";
import { DetailList, DetailRow, SettingRow } from "@yuhuanowo/yunui/patterns";
import { Cpu, SlidersHorizontal } from "lucide-react";
import { ApiError, requestJson, type Connection } from "./api";
import { parseConfig } from "./config-view";
import type { FitResult } from "./admin-models-api";
import { t } from "./i18n/index.ts";
import { detailLabels } from "./data-table-labels";
import { ByteValue } from "./ByteValue";
import { number } from "./ui";
import {
  engineOptions,
  parseProfile,
  pruneCoverage,
  streamMode,
  type EngineOption,
  type OptionName,
  type Profile,
} from "./model-profile";

type OptionsState =
  | { state: "loading" }
  | { state: "ok"; options: EngineOption[] }
  | { state: "forbidden" | "unsupported" }
  | { state: "error"; error: string };

/** The four engine-wide options, from the effective-config rows (admin scope when auth is on). */
export function useEngineOptions(
  connection: Connection,
  enabled: boolean,
): OptionsState {
  const [value, setValue] = useState<OptionsState>({ state: "loading" });
  const keyEpoch = useAdminKeyEpoch();
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    setValue({ state: "loading" });
    requestJson<unknown>(connection, "/yunshu/config", {
      signal: controller.signal,
      search: { include: "stable" },
    })
      .then((payload) => {
        if (controller.signal.aborted) return;
        const parsed = parseConfig(payload);
        setValue(
          parsed
            ? { state: "ok", options: engineOptions(parsed.rows) }
            : { state: "unsupported" },
        );
      })
      .catch((e) => {
        if (controller.signal.aborted) return;
        if (e instanceof ApiError && (e.status === 401 || e.status === 403))
          setValue({ state: "forbidden" });
        else if (e instanceof ApiError && e.status === 404)
          setValue({ state: "unsupported" });
        else
          setValue({
            state: "error",
            error: e instanceof Error ? e.message : String(e),
          });
      });
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, enabled, keyEpoch]);
  return value;
}

function Planned() {
  return (
    <Badge variant="outline" className="ml-2 align-middle">
      {t("models.profile.planned")}
    </Badge>
  );
}

function NotReported() {
  return (
    <span className="text-muted-foreground">
      {t("models.profile.notReported")}
    </span>
  );
}

/** A row only a loaded engine can answer: say so instead of "not reported". */
function whileLoaded(p: Profile): ReactNode {
  return p.serving ? (
    <NotReported />
  ) : (
    <span className="text-muted-foreground">
      {t("models.profile.whileLoaded")}
    </span>
  );
}

function drafterValue(p: Profile): ReactNode {
  const d = p.drafter;
  if (!d) return <NotReported />;
  const head =
    d.kind === "dflash"
      ? t("models.profile.drafter.dflash", { drafter: d.drafter ?? "" })
      : d.kind === "mtp"
        ? t("models.profile.drafter.mtp")
        : t("models.profile.drafter.none");
  return (
    <span className="block space-y-1 text-left">
      <span className="block break-words">
        {head}
        {d.blockSize != null && d.kind !== "none" && (
          <span className="text-muted-foreground">
            {" · "}
            {t("models.profile.drafter.block", { n: d.blockSize })}
          </span>
        )}
        <Planned />
      </span>
      {d.lossless && (
        <span className="block text-xs text-muted-foreground">
          {t("models.profile.drafter.lossless")}
        </span>
      )}
      {d.reason && (
        <span className="block text-xs text-muted-foreground">
          {t("models.profile.drafter.reason", { reason: d.reason })}
        </span>
      )}
    </span>
  );
}

function streamingText(options: OptionsState): ReactNode {
  if (options.state !== "ok") return <NotReported />;
  const row = options.options.find((o) => o.name === "YUNSHU_ESTREAM_RESIDENT");
  const mode = row ? streamMode(row.value) : null;
  if (!mode) return <NotReported />;
  return (
    <span className="block space-y-1">
      <span className="block">
        {mode.mode === "auto"
          ? t("models.profile.stream.auto")
          : mode.mode === "never"
            ? t("models.profile.stream.never")
            : t("models.profile.stream.share", {
                percent: number(mode.share * 100, 0),
              })}
      </span>
      <span className="block text-xs text-muted-foreground">
        {t("models.profile.stream.lossless")}
      </span>
    </span>
  );
}

function prefixText(p: Profile): ReactNode {
  const pc = p.prefixCache;
  if (!pc) return <NotReported />;
  if (pc.supported)
    return pc.hybrid
      ? t("models.profile.prefix.hybrid")
      : t("models.profile.prefix.on");
  return pc.reason
    ? t("models.profile.prefix.off", { reason: pc.reason })
    : t("models.profile.prefix.offNoReason");
}

function quantText(p: Profile): string {
  if (p.quantBits == null) return t("models.profile.quant.none");
  return p.groupSize != null
    ? t("models.profile.quant.bits", { bits: p.quantBits, group: p.groupSize })
    : t("models.profile.quant.bitsOnly", { bits: p.quantBits });
}

const rowSkeleton = <Skeleton className="h-4 w-40" />;

/** Plain facts about this model on this Mac; fixed rows from first paint so nothing shifts. */
export function ModelProfile({
  card,
  cardError,
  loaded,
  fit,
  sizeGb,
  options,
  textModel = true,
}: {
  card: unknown;
  cardError: string;
  loaded: boolean;
  fit: FitResult | null;
  sizeGb: number | null;
  options: OptionsState;
  /** false for ASR / TTS / image / embedding / rerank: no drafter, expert streaming or prefix cache to describe. */
  textModel?: boolean;
}) {
  const profile = card ? parseProfile(card) : null;
  const pending = !card && !cardError;
  const cell = (render: (p: Profile) => ReactNode): ReactNode =>
    profile ? render(profile) : pending ? rowSkeleton : <NotReported />;
  const streamOn =
    options.state === "ok" &&
    options.options.find((o) => o.name === "YUNSHU_ESTREAM_RESIDENT")?.value !==
      0;
  const fitValue = loaded
    ? t("models.profile.fit.loaded")
    : !fit
      ? t("models.profile.fit.unknown")
      : fit.verdict === "wont_fit"
        ? t("models.profile.fit.wontFit")
        : fit.verdict === "tight"
          ? t("models.profile.fit.tight")
          : t("models.profile.fit.fits");
  return (
    <SectionCard
      icon={<Cpu />}
      title={t("models.profile.title")}
      description={t("models.profile.description")}
      data-testid="model-profile"
    >
      {cardError && (
        <Alert className="mb-3" variant="error">
          {t("models.profile.error", { error: cardError })}
        </Alert>
      )}
      <DetailList ariaLabel={t("models.profile.title")}>
        <DetailRow
          labels={detailLabels()}
          label={t("models.profile.row.quant")}
          mono={false}
          value={cell(quantText)}
        />
        {textModel && (
          <DetailRow
            labels={detailLabels()}
            label={t("models.profile.row.drafter")}
            mono={false}
            value={cell(drafterValue)}
          />
        )}
        <DetailRow
          labels={detailLabels()}
          label={t("models.profile.row.weights")}
          mono={false}
          value={
            sizeGb != null && sizeGb > 0 ? (
              <span className="tabular-nums">{`${number(sizeGb)} GB`}</span>
            ) : profile?.weightsBytes != null ? (
              <ByteValue bytes={profile.weightsBytes} />
            ) : (
              <NotReported />
            )
          }
        />
        <DetailRow
          labels={detailLabels()}
          label={t("models.profile.row.fit")}
          mono={false}
          value={fitValue}
        />
        {textModel && (
          <DetailRow
            labels={detailLabels()}
            label={t("models.profile.row.streaming")}
            mono={false}
            value={
              options.state === "loading" ? rowSkeleton : streamingText(options)
            }
          />
        )}
        {textModel && (
          <DetailRow
            labels={detailLabels()}
            label={t("models.profile.row.prefix")}
            mono={false}
            value={cell(prefixText)}
          />
        )}
        <DetailRow
          labels={detailLabels()}
          label={t("models.profile.row.tier")}
          mono={false}
          value={cell((p) =>
            p.support ? (
              tierText(p.support.tier, p.support.label, p.support.family)
            ) : (
              <NotReported />
            ),
          )}
        />
        {textModel && (
          <>
            <DetailRow
              labels={detailLabels()}
              label={t("models.profile.row.layer")}
              mono={false}
              value={cell((p) =>
                p.serving?.layer ? p.serving.layer : whileLoaded(p),
              )}
            />
            <DetailRow
              labels={detailLabels()}
              label={t("models.profile.row.drafterUsed")}
              mono={false}
              value={cell((p) => {
                const d = p.serving?.drafter;
                if (!d) return whileLoaded(p);
                return d.inUse
                  ? t("models.profile.drafterUsed.yes", { kind: d.kind ?? "" })
                  : t("models.profile.drafterUsed.no");
              })}
            />
            <DetailRow
              labels={detailLabels()}
              label={t("models.profile.row.resident")}
              mono={false}
              value={cell((p) => {
                const e = p.serving?.expertStreaming;
                if (!e) return whileLoaded(p);
                if (!e.active) return t("models.profile.resident.none");
                return e.residentShare != null ? (
                  t("models.profile.resident.share", {
                    percent: Math.round(e.residentShare * 100),
                  })
                ) : (
                  <NotReported />
                );
              })}
            />
          </>
        )}
      </DetailList>
      {fit && fit.verdict !== "fits" && !loaded && streamOn && (
        <p
          className="mt-3 text-xs text-muted-foreground"
          data-testid="profile-stream-note"
        >
          {t("models.profile.fit.streamNote")}
        </p>
      )}
      {textModel && (
        <p className="mt-3 text-xs text-muted-foreground">
          {t("models.profile.missing.body")}
        </p>
      )}
    </SectionCard>
  );
}

const OPTION_KEYS: Record<OptionName, "kvPrecision" | "resident" | "prune"> = {
  YUNSHU_KV_PRECISION: "kvPrecision",
  YUNSHU_ESTREAM_RESIDENT: "resident",
  YUNSHU_ESTREAM_PRUNE_COVERAGE: "prune",
};

function optionValue(o: EngineOption): string {
  if (o.name === "YUNSHU_ESTREAM_PRUNE_COVERAGE") {
    const c = pruneCoverage(o.value);
    return c == null
      ? t("models.options.prune.off")
      : t("models.options.prune.value", { percent: number(c * 100, 1) });
  }
  if (o.name === "YUNSHU_ESTREAM_RESIDENT") {
    const m = streamMode(o.value);
    if (!m) return String(o.value);
    return m.mode === "auto"
      ? t("models.profile.stream.auto")
      : m.mode === "never"
        ? t("models.profile.stream.never")
        : t("models.profile.stream.share", {
            percent: number(m.share * 100, 0),
          });
  }
  return String(o.value);
}

function Choice({ o, choice }: { o: EngineOption; choice: string }) {
  const current = String(o.value) === choice;
  const isDefault = String(o.default) === choice;
  const lossy = o.qualityChanging && !isDefault;
  return (
    <Badge
      data-choice={choice}
      data-current={current}
      data-lossy={lossy}
      variant={current && lossy ? "warning" : current ? "secondary" : "outline"}
    >
      {choice}
      {isDefault && <span>· {t("models.options.default")}</span>}
    </Badge>
  );
}

function OptionRow({ o }: { o: EngineOption }) {
  const key = OPTION_KEYS[o.name];
  const applies =
    o.applies === "live" || o.applies === "reload" || o.applies === "restart"
      ? t(`models.options.applies.${o.applies}`)
      : null;
  return (
    <div
      data-testid={`option-${o.name}`}
      data-quality-changing={o.qualityChanging}
      data-active={o.active}
    >
      <SettingRow
        title={
          <span className="inline-flex flex-wrap items-center gap-2">
            {t(`models.options.${key}.name`)}
            <Badge variant={o.qualityChanging ? "warning" : "success"}>
              {o.qualityChanging
                ? t("models.options.qualityChanging")
                : t("models.options.lossless")}
            </Badge>
          </span>
        }
        description={
          <span className="block space-y-1">
            {o.choices.length > 0 && (
              <span className="flex flex-wrap gap-1.5" role="list">
                {o.choices.map((c) => (
                  <Choice key={c} o={o} choice={c} />
                ))}
              </span>
            )}
            <span className="block">{t(`models.options.${key}.help`)}</span>
            <span className="block">
              {[
                applies && t("models.options.applies", { when: applies }),
                t("models.options.source", { source: o.source }),
              ]
                .filter(Boolean)
                .join(" · ")}
            </span>
          </span>
        }
        control={
          <span className="text-sm">
            <span className="text-muted-foreground">
              {t("models.options.current")}:{" "}
            </span>
            <span className={o.active ? "text-warning" : undefined}>
              {optionValue(o)}
            </span>
          </span>
        }
      />
    </div>
  );
}

export function EngineOptionsCard({ options }: { options: OptionsState }) {
  const { address } = useSignals();
  return (
    <SectionCard
      icon={<SlidersHorizontal />}
      title={t("models.options.title")}
      description={t("models.options.description")}
      data-testid="engine-options"
      action={
        <a className="text-sm underline underline-offset-2" href="#/settings">
          {t("models.options.change")}
        </a>
      }
    >
      {options.state === "ok" ? (
        <div className="min-h-24">
          {options.options.map((o) => (
            <OptionRow key={o.name} o={o} />
          ))}
        </div>
      ) : (
        <StateMessage
          className="min-h-24"
          size="line"
          role={options.state === "error" ? "alert" : "status"}
          status={
            options.state === "loading"
              ? "loading"
              : options.state === "error"
                ? "error"
                : "empty"
          }
          title={
            options.state === "loading"
              ? t("models.options.loading")
              : options.state === "forbidden"
                ? t("models.options.forbidden")
                : options.state === "unsupported"
                  ? t("models.options.unsupported")
                  : t("models.options.error", {
                      error: options.state === "error" ? options.error : "",
                    })
          }
        />
      )}
      {options.state === "forbidden" && <AdminKeyButton baseUrl={address} />}
    </SectionCard>
  );
}
