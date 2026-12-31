import type { ChatComposerLabels } from "@yuhuanowo/yunui/chat";
import { t } from "./i18n/index.ts";

/** Every word YunUI's composer can say that is the same wherever one stands; a page adds what is its own. */
export const composerLabels = (): ChatComposerLabels => ({
  prompt: t("work.box.prompt"),
  commands: t("work.box.commands"),
  noCommands: t("work.box.noCommands"),
  noMatchingCommands: t("work.box.noMatchingCommands"),
  noMatchingSources: t("work.box.noMatchingSources"),
  searchModels: t("work.box.searchModels"),
  noMatchingModels: t("work.box.noMatchingModels"),
  queue: t("work.box.queue"),
  editQueued: t("work.box.editQueued"),
  queuedMessage: t("work.box.queuedMessage"),
  removeQueued: t("work.box.removeQueued"),
  moveQueued: t("work.box.moveQueued"),
  moreQueued: (n) => t("work.box.moreQueued", { n }),
  lessQueued: t("work.box.lessQueued"),
  reorder: {
    instructions: t("work.box.reorderHow"),
    pickedUp: (name, n, all) => t("work.box.picked", { name, n, all }),
    moved: (_, n, all) => t("work.box.moved", { n, all }),
    dropped: (_, n, all) => t("work.box.dropped", { n, all }),
    cancelled: (_, n) => t("work.box.cancelled", { n }),
  },
  putBack: t("work.box.putBack"),
  quoting: t("work.box.quoting"),
  removeQuote: t("work.box.removeQuote"),
  voice: t("work.box.voice"),
  recording: t("work.box.recording"),
  stopShortcut: "Esc",
  attach: t("work.box.attach"),
  drop: t("work.box.drop"),
  more: t("work.box.more"),
  tools: t("work.box.tools"),
});
/** The transcript's own words. */
export const chatListLabels = () => ({
  previousTurn: t("work.box.previousTurn"),
  nextTurn: t("work.box.nextTurn"),
  newMessages: (n: number) => t("work.box.newMessages", { n }),
});
export const foldLabels = () => ({
  showMore: t("work.box.showMore"),
  showLess: t("work.box.showLess"),
});
