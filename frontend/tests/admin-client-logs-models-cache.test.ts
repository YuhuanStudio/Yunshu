import assert from "node:assert/strict";
import test from "node:test";
import { ApiError } from "../src/api.ts";
import { clearCache } from "../src/admin-cache-api.ts";
import {
  downloadBundle,
  fetchLogs,
  streamLogs,
  type LogRecord,
} from "../src/admin-logs-api.ts";
import { saveBlob } from "../src/save-blob.ts";
import {
  orUnsupported,
  parseJob,
  UNSUPPORTED,
} from "../src/admin-models-api.ts";

const c = { baseUrl: "http://localhost:8000", token: "tok" };
const json = (v: unknown, status = 200) =>
  new Response(JSON.stringify(v), {
    status,
    headers: { "Content-Type": "application/json" },
  });

async function withFetch(
  answer: (url: string, init: RequestInit) => Response,
  run: (calls: { url: string; init: RequestInit }[]) => Promise<void>,
) {
  const real = globalThis.fetch;
  const calls: { url: string; init: RequestInit }[] = [];
  globalThis.fetch = (async (url: string | URL, init: RequestInit = {}) => {
    calls.push({ url: String(url), init });
    return answer(String(url), init);
  }) as typeof fetch;
  try {
    await run(calls);
  } finally {
    globalThis.fetch = real;
  }
}

test("clearCache POSTs tier and model and reads freed bytes", async () => {
  await withFetch(
    () => json({ freed_bytes: 42, cleared: ["a", "b"] }),
    async (calls) => {
      const r = await clearCache(c, { tier: "ssd", model: "m" });
      assert.deepEqual(r, { freedBytes: 42, cleared: 2 });
      assert.equal(
        calls[0].url,
        "http://localhost:8000/v1/yunshu/cache/tiers/clear",
      );
      assert.equal(calls[0].init.method, "POST");
      assert.deepEqual(JSON.parse(String(calls[0].init.body)), {
        tier: "ssd",
        model: "m",
      });
    },
  );
  await withFetch(
    () => json({ freed_bytes: "x" }),
    async () => {
      assert.deepEqual(await clearCache(c, { tier: null, model: null }), {
        freedBytes: null,
        cleared: 0,
      });
    },
  );
});

test("clearCache raises ApiError on a non-2xx answer", async () => {
  await withFetch(
    () => json({}, 500),
    async () => {
      await assert.rejects(
        clearCache(c, { tier: "ram", model: null }),
        (e: ApiError) => e instanceof ApiError && e.status === 500,
      );
    },
  );
});

test("orUnsupported maps 404/405 to UNSUPPORTED and rethrows other errors", async () => {
  assert.equal(await orUnsupported(async () => 7), 7);
  assert.equal(
    await orUnsupported(async () => {
      throw new ApiError("gone", 404);
    }),
    UNSUPPORTED,
  );
  assert.equal(
    await orUnsupported(async () => {
      throw new ApiError("no", 405);
    }),
    UNSUPPORTED,
  );
  await assert.rejects(
    orUnsupported(async () => {
      throw new ApiError("boom", 500);
    }),
    (e: ApiError) => e.status === 500,
  );
  await assert.rejects(
    orUnsupported(async () => {
      throw new Error("plain");
    }),
    /plain/,
  );
});

test("parseJob reads fields and falls back to failed for an unknown state", () => {
  const j = parseJob({
    id: "j1",
    repo: "org/m",
    state: "running",
    allow_patterns: ["*.json", 3],
    bytes_total: 10,
    bytes_done: "x",
    registered: true,
  });
  assert.equal(j.id, "j1");
  assert.equal(j.state, "running");
  assert.deepEqual(j.patterns, ["*.json"]);
  assert.equal(j.bytesTotal, 10);
  assert.equal(j.bytesDone, null);
  assert.equal(j.registered, true);
  assert.equal(j.alreadyPresent, false);
  const bad = parseJob({ state: "exploded" });
  assert.equal(bad.state, "failed");
  assert.equal(parseJob(null).id, "");
});

test("fetchLogs builds the query, parses records and drops malformed ones", async () => {
  await withFetch(
    () =>
      json({
        records: [
          { id: 1, t: 2, level: "info", logger: "l", msg: "m" },
          { id: "bad" },
        ],
        next_id: 9,
      }),
    async (calls) => {
      const page = await fetchLogs(c, { level: "warning", since_id: 4, q: "" });
      assert.equal(page.records.length, 1);
      assert.equal(page.records[0].level, "INFO");
      assert.equal(page.next_id, 9);
      assert.equal(page.capacity, 2000);
      const u = new URL(calls[0].url);
      assert.equal(u.pathname, "/v1/yunshu/logs");
      assert.equal(u.searchParams.get("level"), "warning");
      assert.equal(u.searchParams.get("since_id"), "4");
      assert.equal(u.searchParams.has("q"), false);
      assert.equal(
        new Headers(calls[0].init.headers).get("Authorization"),
        "Bearer tok",
      );
    },
  );
});

test("fetchLogs raises ApiError on HTTP errors and a bad body shape", async () => {
  await withFetch(
    () => json({}, 403),
    async () => {
      await assert.rejects(fetchLogs(c, {}), (e: ApiError) => e.status === 403);
    },
  );
  await withFetch(
    () => json({ nope: true }),
    async () => {
      await assert.rejects(fetchLogs(c, {}), /bad shape/);
    },
  );
});

test("streamLogs delivers records split across chunks and skips broken events", async () => {
  const enc = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(ctl) {
      ctl.enqueue(enc.encode(': ka\n\ndata: {"id":1,"t":1,"msg":"a"}\n\nda'));
      ctl.enqueue(
        enc.encode('ta: {broken\n\ndata: {"id":2,"t":2,"msg":"b"}\n\n'),
      );
      ctl.close();
    },
  });
  await withFetch(
    () => new Response(body, { status: 200 }),
    async (calls) => {
      const got: LogRecord[] = [];
      let opened = 0;
      await streamLogs(
        c,
        { level: "info" },
        (r) => got.push(r),
        new AbortController().signal,
        () => opened++,
      );
      assert.deepEqual(
        got.map((r) => r.id),
        [1, 2],
      );
      assert.equal(opened, 1);
      assert.equal(new URL(calls[0].url).pathname, "/v1/yunshu/logs/stream");
      assert.equal(
        new Headers(calls[0].init.headers).get("Accept"),
        "text/event-stream",
      );
    },
  );
});

test("streamLogs rejects with the status when the server refuses", async () => {
  await withFetch(
    () => new Response("no", { status: 404 }),
    async () => {
      let opened = false;
      await assert.rejects(
        streamLogs(
          c,
          {},
          () => undefined,
          new AbortController().signal,
          () => {
            opened = true;
          },
        ),
        (e: ApiError) => e.status === 404,
      );
      assert.equal(opened, false);
    },
  );
});

type FakeAnchor = {
  href: string;
  download: string;
  clicks: number;
  click(): void;
};

function withDom(run: (anchors: FakeAnchor[], urls: Blob[]) => Promise<void>) {
  const g = globalThis as Record<string, unknown>;
  const realDoc = g.document;
  const realCreate = URL.createObjectURL;
  const realRevoke = URL.revokeObjectURL;
  const realTimeout = globalThis.setTimeout;
  const anchors: FakeAnchor[] = [];
  const blobs: Blob[] = [];
  g.document = {
    createElement: () => {
      const a: FakeAnchor = {
        href: "",
        download: "",
        clicks: 0,
        click() {
          this.clicks++;
        },
      };
      anchors.push(a);
      return a;
    },
  };
  URL.createObjectURL = ((b: Blob) => {
    blobs.push(b);
    return "blob:fake";
  }) as typeof URL.createObjectURL;
  URL.revokeObjectURL = (() => undefined) as typeof URL.revokeObjectURL;
  // do not leave a 1 s timer behind
  globalThis.setTimeout = (() => 0) as unknown as typeof setTimeout;
  return run(anchors, blobs).finally(() => {
    g.document = realDoc;
    URL.createObjectURL = realCreate;
    URL.revokeObjectURL = realRevoke;
    globalThis.setTimeout = realTimeout;
  });
}

test("saveBlob clicks an anchor with the object URL and file name", async () => {
  await withDom(async (anchors, blobs) => {
    const blob = new Blob(["hi"]);
    saveBlob("x.txt", blob);
    assert.equal(anchors.length, 1);
    assert.equal(anchors[0].href, "blob:fake");
    assert.equal(anchors[0].download, "x.txt");
    assert.equal(anchors[0].clicks, 1);
    assert.equal(blobs[0], blob);
  });
});

test("downloadBundle uses the server's file name, else a default, and raises on errors", async () => {
  await withDom(async (anchors) => {
    await withFetch(
      () =>
        new Response("{}", {
          status: 200,
          headers: { "content-disposition": 'attachment; filename="b-1.json"' },
        }),
      async (calls) => {
        assert.equal(await downloadBundle(c), "b-1.json");
        assert.equal(anchors[0].download, "b-1.json");
        assert.equal(new URL(calls[0].url).pathname, "/v1/yunshu/bundle");
      },
    );
    await withFetch(
      () => new Response("{}", { status: 200 }),
      async () => {
        assert.match(await downloadBundle(c), /^yunshu-bundle-\d+\.json$/);
      },
    );
    await withFetch(
      () => new Response("no", { status: 401 }),
      async () => {
        await assert.rejects(
          downloadBundle(c),
          (e: ApiError) => e.status === 401,
        );
        assert.equal(anchors.length, 2);
      },
    );
  });
});
