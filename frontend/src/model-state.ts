import { t } from "./i18n/index.ts";
import { elapsed, type Model } from "./ui";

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
