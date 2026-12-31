import { rowLabels } from "./copy-labels.ts";
import { useEffect, useState } from "react";
import { StatusIndicator } from "@yuhuanowo/yunui";
import { DetailList, DetailRow } from "@yuhuanowo/yunui/patterns";
import { t } from "./i18n/index.ts";
import type { Connection } from "./api.ts";
import {
  getFit,
  UNSUPPORTED,
  type FitResult,
  type Unsupported,
} from "./admin-models-api.ts";
import { ByteValue } from "./ByteValue.tsx";
import { modelLabel } from "./ui";

/** The verdict as one sentence: a model that fits only once others are gone says so. */
export function FitVerdict({ fit }: { fit: FitResult }) {
  return (
    <StatusIndicator
      status={
        fit.verdict === "wont_fit"
          ? "busy"
          : fit.verdict === "tight"
            ? "away"
            : fit.wouldEvict.length
              ? "neutral"
              : "online"
      }
    >
      <span className="text-sm text-foreground">
        {t(
          fit.verdict === "wont_fit"
            ? "models.fit.wontFit"
            : fit.wouldEvict.length
              ? "models.fit.afterUnload"
              : fit.verdict === "tight"
                ? "models.fit.tight"
                : "models.fit.fits",
        )}
      </span>
    </StatusIndicator>
  );
}

/** The arithmetic of loading one model, and what would be unloaded for it. */
export function FitPanel({ fit }: { fit: FitResult }) {
  const spare =
    fit.freeBytes != null && fit.neededBytes != null
      ? fit.freeBytes - fit.neededBytes
      : null;
  const row = (label: string, bytes: number | null | undefined) => (
    <DetailRow
      label={label}
      value={<ByteValue bytes={bytes} />}
      labels={rowLabels()}
    />
  );
  return (
    <div data-testid="fit-panel" data-verdict={fit.verdict}>
      <DetailList>
        {row(t("models.fit.needed"), fit.neededBytes)}
        {row(t("models.fit.free"), fit.freeBytes)}
        {spare != null && spare >= 0 && row(t("models.fit.spare"), spare)}
        {fit.wouldEvict.length > 0 && (
          <DetailRow
            label={t("models.fit.wouldEvict")}
            title={fit.wouldEvict.join("\n")}
            mono={false}
            value={
              <span data-testid="fit-evict">
                {fit.wouldEvict.map(modelLabel).join(", ")}
              </span>
            }
            labels={rowLabels()}
          />
        )}
      </DetailList>
      <p className="mt-3 text-xs text-muted-foreground">
        {t("models.fit.weights")} <ByteValue bytes={fit.weightsBytes} />
        {" · "}
        {t("models.fit.kv")} <ByteValue bytes={fit.kvReserveBytes} />
        {fit.estimated && ` · ${t("models.fit.estimated")}`}
      </p>
    </div>
  );
}

/** Fetch the fit once per model while `enabled`; "unsupported" hides the feature. */
export function useFit(
  connection: Connection,
  id: string,
  enabled: boolean,
): { fit: FitResult | null; unsupported: boolean; error: string } {
  const [state, setState] = useState<{
    fit: FitResult | null;
    unsupported: boolean;
    error: string;
  }>({ fit: null, unsupported: false, error: "" });
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    setState({ fit: null, unsupported: false, error: "" });
    getFit(connection, id, controller.signal)
      .then((v: FitResult | Unsupported) => {
        if (controller.signal.aborted) return;
        setState(
          v === UNSUPPORTED
            ? { fit: null, unsupported: true, error: "" }
            : { fit: v, unsupported: false, error: "" },
        );
      })
      .catch((e) => {
        if (!controller.signal.aborted)
          setState({
            fit: null,
            unsupported: false,
            error: e instanceof Error ? e.message : String(e),
          });
      });
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, id, enabled]);
  return state;
}
