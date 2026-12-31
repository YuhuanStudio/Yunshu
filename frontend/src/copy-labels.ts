import { t } from "./i18n/index.ts";

/** YunUI's copy controls say their words in the console's language; `copy` names what is copied. */
export const copyLabels = (copy: string = t("common.copy")) => ({
  copy,
  copied: t("common.copied"),
  failed: t("common.copyFailed"),
});

/** The words of the folded raw error that Alert, StateMessage and EmptyState take as `details`. */
export const detailsLabels = () => ({
  details: t("common.details"),
  ...copyLabels(),
});
