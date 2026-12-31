import type { Page } from "@playwright/test";

/**
 * The stubbed engine behaves as a quiet real one: its change feed says what there is once and then nothing, and the
 * model cards come late (the gateway builds them on the first ask). A stub that answers the feed with 404 makes the
 * console poll and redraw all the time, which hides a page that reads the cards without listening for them. A spec
 * with a feed of its own keeps it: this stands in only where there is none.
 */
export async function quietFeed(
  page: Pick<Page, "addInitScript">,
  late = 1500,
) {
  await page.addInitScript((late) => {
    const next = window.fetch.bind(window);
    window.fetch = async (input, init) => {
      const url = new URL(
        String(input instanceof Request ? input.url : input),
        location.href,
      );
      if (url.pathname.endsWith("/v1/models")) {
        await new Promise((later) => setTimeout(later, late));
        return next(input, init);
      }
      if (!url.pathname.endsWith("/yunshu/events")) return next(input, init);
      const own = await next(input, init);
      if (own.ok) return own;
      const headers = init?.headers;
      const status = await next(
        url.href.replace(/yunshu\/events.*$/, "yunshu/status"),
        { headers },
      );
      if (!status.ok) return own;
      const text = new TextEncoder().encode(
        `event: hello\nid: 1\ndata: {"boot_id":"b","topics":["status"]}\n\n` +
          `event: status\nid: 1\ndata: {"v":1,"skipped":0,"d":${JSON.stringify(await status.json())}}\n\n`,
      );
      return new Response(
        new ReadableStream({ start: (c) => c.enqueue(text) }),
        { headers: { "Content-Type": "text/event-stream" } },
      );
    };
  }, late);
}
