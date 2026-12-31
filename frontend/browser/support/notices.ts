import type { Page } from "@playwright/test";

/** The shell's stack of notices (YunUI NoticeStack). */
export const noticeStack = (page: Page) =>
  page.locator('[data-yunui="notice-stack"]');

/** One notice by the state it says: connection-state, outage-calm, outage-down, load-error, watch-alert,
 *  console-build, notice, busy. Only the one on top is drawn until the stack is opened. */
export const noticeOf = (page: Page, name: string) =>
  noticeStack(page)
    .locator("li")
    .filter({ has: page.locator(`[data-notice="${name}"]`) });
