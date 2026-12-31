import type { Page } from "@playwright/test";

/**
 * The change feed of a quiet engine: it says what there is once and then nothing, so a page redraws only for what it
 * listens to. A stub that answers the feed with 404 makes the console poll, which hides a page that reads the model
 * cards without listening for them.
 */
export async function quietFeed(page: Page, status: object) {
  await page.addInitScript((data) => {
    const next = window.fetch.bind(window);
    window.fetch = async (input, init) => {
      const url = String(input instanceof Request ? input.url : input);
      if (!url.includes("/yunshu/events")) return next(input, init);
      const text = new TextEncoder().encode(
        `event: hello\nid: 1\ndata: {"boot_id":"b","topics":["status"]}\n\n` +
          `event: status\nid: 1\ndata: {"v":1,"skipped":0,"d":${data}}\n\n`,
      );
      return new Response(
        new ReadableStream({ start: (c) => c.enqueue(text) }),
        { headers: { "Content-Type": "text/event-stream" } },
      );
    };
  }, JSON.stringify(status));
}
