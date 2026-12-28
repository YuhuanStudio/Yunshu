import { t } from "./i18n/index.ts";

/** YunUI's ConversationList in the console's words. */
export const conversationLabels = () => ({
  list: t("playground.library.tab.history"),
  search: t("playground.library.history.search"),
  today: t("playground.library.history.today"),
  yesterday: t("playground.library.history.yesterday"),
  week: t("playground.library.history.week"),
  month: t("playground.library.history.month"),
  more: t("requests.list.moreActions"),
  rename: t("playground.library.history.rename"),
  renameField: t("playground.library.history.renameField"),
  delete: t("playground.server.delete"),
  pin: t("playground.library.history.pin"),
  unpin: t("playground.library.history.unpin"),
  pinned: t("playground.library.history.pinned"),
  undo: t("playground.header.undo"),
  deleted: (title: string) =>
    t("playground.library.history.deleted", { title }),
  dismiss: t("playground.error.dismiss"),
  empty: t("playground.library.history.empty"),
  noMatches: t("playground.library.history.noMatch"),
  loading: t("playground.server.loading"),
});
