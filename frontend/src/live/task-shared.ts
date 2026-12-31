/** The one bus of the page: tasks go on when the conversation is closed, and are there when it is opened again. */
import { helperExecutor } from "./helper-executor";
import type { Connection } from "../api";
import { getLocale, t } from "../i18n/index.ts";
import { modelLabel } from "../ui";
import { systemNotify } from "../system-notify";
import { loadChoice, searchesWith, type LiveChoice } from "./live-models";
import { TaskBus } from "./task-bus";
import {
  agentExecutor,
  pictureExecutor,
  searchExecutor,
} from "./task-executors";

const KEY = "yunshu.live.tasks";

let bus: TaskBus | null = null;
let now: Connection;

const words = () => ({
  searching: (query: string) =>
    t("studio.live.task.searching", { query }).trim(),
  drawing: t("studio.live.task.drawing"),
  tool: (name: string) => t("studio.live.task.tool", { name }),
  working: t("studio.live.task.working"),
  noPicture: t("studio.live.task.noPicture"),
  noAnswer: t("studio.live.task.noAnswer"),
  nothing: t("studio.live.task.noResult"),
  noRoom: (model: string) =>
    t("studio.live.task.noRoom", { model: modelLabel(model) }),
  wouldUnload: (model: string, others: readonly string[]) =>
    t("studio.live.task.wouldUnload", {
      model: modelLabel(model),
      others: new Intl.ListFormat(getLocale()).format(others.map(modelLabel)),
    }),
  declined: t("studio.live.task.declined"),
});

let call: Pick<LiveChoice, "main" | "task"> | undefined;
/** The models of the call that begins, as they were worked out for it. */
export const callsWith = (choice: LiveChoice) => {
  call = { main: choice.main, task: choice.task };
};

export function taskBus(connection: Connection): TaskBus {
  now = connection;
  if (bus) return bus;
  const at = () => now;
  const search = searchExecutor(
    at,
    () => searchesWith(loadChoice(), call),
    words,
  );
  const picture = pictureExecutor(at, words);
  const agent = agentExecutor(at, loadChoice, words);
  const helper = helperExecutor(at, loadChoice, words);
  // each is offered only while it can do something
  const executors = {
    get search() {
      return loadChoice().web === false ? undefined : search;
    },
    get picture() {
      return loadChoice().draw ? picture : undefined;
    },
    get helper() {
      return loadChoice().helper ? helper : undefined;
    },
    get agent() {
      const chosen = loadChoice();
      return chosen.harness && chosen.project ? agent : undefined;
    },
  };
  bus = new TaskBus(executors, {
    load: () => localStorage.getItem(KEY),
    save: (text) => localStorage.setItem(KEY, text),
  });
  // the page may be out of sight when something comes back
  bus.onNews((_, news) =>
    systemNotify(news === "question" ? "approval" : "reply"),
  );
  return bus;
}
