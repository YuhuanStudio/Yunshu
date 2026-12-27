import { t } from "./i18n/index.ts";

/** The words of YunUI's FileDropzone when it turns a file away (it takes them as props, not from `useT`). */
export const dropLabels = () => ({
  wrongType: t("common.drop.wrongType"),
  dismiss: (name: string) => t("common.drop.dismiss", { name }),
  list: t("common.drop.list"),
});
