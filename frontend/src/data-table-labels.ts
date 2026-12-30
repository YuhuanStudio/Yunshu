import type { DataTableLabels } from "@yuhuanowo/yunui/patterns";
import { t } from "./i18n/index.ts";

/** DataTable's own words are English unless the host gives them. */
export const tableLabels = (): DataTableLabels => ({
  selectAll: t("models.table.selectAll"),
  selectRow: (name) => t("models.table.selectRow", { name }),
  selected: (n) => t("models.table.selected", { n }),
  clear: t("models.table.clear"),
  more: t("models.table.more"),
  resizeColumn: (column) => t("models.table.resize", { column }),
  rowActions: (name) => t("models.table.rowActions", { name }),
  loading: t("models.table.loading"),
  empty: t("models.table.empty"),
  emptyDescription: "",
  noResults: t("models.table.noResults"),
  noResultsDescription: "",
  error: t("models.table.error"),
  retry: t("models.table.retry"),
  moreScroll: t("models.table.scroll"),
});

/** DetailRow's words for a value it had to cut, English unless given. */
export const detailLabels = () => ({
  showAll: t("models.detail.showMore"),
  showLess: t("models.detail.showLess"),
});
