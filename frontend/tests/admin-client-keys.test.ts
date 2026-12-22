import assert from "node:assert/strict";
import test from "node:test";
import {
  createKey,
  deleteKey,
  epochToLocal,
  getKeyList,
  getUsage,
  listKeys,
  localToEpoch,
  parseKey,
  parseKeyList,
  parseKeyProblem,
  parseUsage,
  patchKey,
  rotateKey,
  todayUsage,
  type Quotas,
} from "../src/admin-keys-api.ts";
import { AdminError } from "../src/admin-settings-api.ts";

const c = { baseUrl: "http://localhost:8000", token: "tok" };
type Call = { url: string; method: string; auth: string | null; body: unknown };

async function withFetch(
  answer: (call: Call) => Response,
  run: (calls: Call[]) => Promise<void>,
) {
  const real = globalThis.fetch;
  const calls: Call[] = [];
  globalThis.fetch = (async (url: string | URL, init?: RequestInit) => {
    const call: Call = {
      url: String(url),
      method: init?.method ?? "GET",
      auth: new Headers(init?.headers).get("Authorization"),
      body: init?.body ? JSON.parse(String(init.body)) : undefined,
    };
    calls.push(call);
    return answer(call);
  }) as typeof fetch;
  try {
    await run(calls);
  } finally {
    globalThis.fetch = real;
  }
}
const json = (v: unknown, status = 200) =>
  new Response(JSON.stringify(v), {
    status,
    headers: { "Content-Type": "application/json" },
  });

const rawKey = { id: "k1", name: "dev", prefix: "ys-ab", created: 5 };
const noQuota: Quotas = {
  requests_per_day: 0 as unknown as null,
  tokens_per_day: 100,
  max_concurrent: null,
};

test("parseKey applies defaults and rejects records without an id", () => {
  assert.equal(parseKey(null), null);
  assert.equal(parseKey({ name: "x" }), null);
  const k = parseKey(rawKey)!;
  assert.deepEqual(k.scopes, ["infer"]);
  assert.equal(k.enabled, true);
  assert.equal(k.expires, null);
  assert.deepEqual(k.window, { requests: 0, tokens: 0, inflight: 0 });
  const k2 = parseKey({
    ...rawKey,
    enabled: false,
    scopes: ["admin", "bogus"],
    quotas: { max_concurrent: 2, tokens_per_day: "x" },
    last_used: 9,
  })!;
  assert.equal(k2.enabled, false);
  assert.deepEqual(k2.scopes, ["admin"]);
  assert.equal(k2.quotas.max_concurrent, 2);
  assert.equal(k2.quotas.tokens_per_day, null);
  assert.equal(k2.lastUsed, 9);
});

test("parseKeyList drops bad rows and returns null for a bad shape", () => {
  assert.equal(parseKeyList({ data: "no" }), null);
  assert.equal(parseKeyList(null), null);
  const l = parseKeyList({ data: [rawKey, 3, { name: "noid" }] })!;
  assert.deepEqual(
    l.map((k) => k.id),
    ["k1"],
  );
});

test("parseUsage keeps valid rows and defaults counters", () => {
  assert.deepEqual(parseUsage({}), []);
  const u = parseUsage({
    data: [
      { key: "k1", day: "2026-01-02", requests: 3, prompt_tokens: 4 },
      { key: "k1" },
      "x",
    ],
  });
  assert.equal(u.length, 1);
  assert.equal(u[0].name, "k1");
  assert.equal(u[0].promptTokens, 4);
  assert.equal(u[0].completionTokens, 0);
});

test("todayUsage sums only the key's UTC-day rows", () => {
  const now = Date.UTC(2026, 0, 2, 12);
  const row = (key: string, day: string, r: number) => ({
    key,
    name: key,
    day,
    requests: r,
    promptTokens: r * 10,
    completionTokens: 1,
    cachedTokens: 0,
    errors: 0,
  });
  const usage = [
    row("k1", "2026-01-02", 2),
    row("k1", "2026-01-02", 1),
    row("k1", "2026-01-01", 9),
    row("k2", "2026-01-02", 7),
  ];
  assert.deepEqual(todayUsage(usage, "k1", now), { requests: 3, tokens: 32 });
  assert.deepEqual(todayUsage(usage, "none", now), { requests: 0, tokens: 0 });
});

test("localToEpoch and epochToLocal round-trip and handle empty or bad input", () => {
  assert.equal(localToEpoch(""), null);
  assert.equal(localToEpoch("garbage"), null);
  const v = "2026-03-04T05:06";
  assert.equal(localToEpoch(v), Math.floor(new Date(v).getTime() / 1000));
  assert.equal(epochToLocal(localToEpoch(v)), v);
  assert.equal(epochToLocal(null), "");
});

test("listKeys GETs /yunshu/keys with the bearer and parses the list", async () => {
  await withFetch(
    () => json({ data: [rawKey] }),
    async (calls) => {
      const keys = await listKeys(c);
      assert.equal(keys[0].id, "k1");
      assert.equal(calls[0].url, "http://localhost:8000/v1/yunshu/keys");
      assert.equal(calls[0].method, "GET");
      assert.equal(calls[0].auth, "Bearer tok");
    },
  );
});

test("listKeys raises AdminError on a bad shape and on 403", async () => {
  await withFetch(
    () => json({ nope: 1 }),
    async () => {
      await assert.rejects(listKeys(c), (e: AdminError) => e.code === "shape");
    },
  );
  await withFetch(
    () => json({ detail: {} }, 403),
    async () => {
      await assert.rejects(listKeys(c), (e: AdminError) => e.denied);
    },
  );
});

test("getUsage asks for the day window and parses rows", async () => {
  await withFetch(
    () => json({ data: [{ key: "k1", day: "d" }] }),
    async (calls) => {
      assert.equal((await getUsage(c, 7)).length, 1);
      assert.equal(
        calls[0].url,
        "http://localhost:8000/v1/yunshu/usage?since=7d&group=day",
      );
    },
  );
  await withFetch(
    () => json({}, 500),
    async () => {
      await assert.rejects(getUsage(c, 7), AdminError);
    },
  );
});

test("createKey trims the name, cleans quotas and returns the one-time secret", async () => {
  await withFetch(
    () => json({ ...rawKey, secret: "ys-secret" }),
    async (calls) => {
      const r = await createKey(c, {
        name: "  dev ",
        scopes: ["infer"],
        quotas: noQuota,
        requestClass: "background",
        expires: null,
      });
      assert.equal(r.secret, "ys-secret");
      assert.equal(calls[0].method, "POST");
      assert.deepEqual(calls[0].body, {
        name: "dev",
        scopes: ["infer"],
        quotas: {
          requests_per_day: null,
          tokens_per_day: 100,
          max_concurrent: null,
        },
        expires: null,
        class: "background",
      });
    },
  );
});

test("a key's class is read from the engine and patched under its wire name", async () => {
  assert.equal(parseKey(rawKey)?.requestClass, "interactive");
  assert.equal(
    parseKey({ ...rawKey, class: "background" })?.requestClass,
    "background",
  );
  await withFetch(
    () => json({ ...rawKey, class: "background" }),
    async (calls) => {
      const k = await patchKey(c, "k1", { requestClass: "background" });
      assert.equal(k.requestClass, "background");
      assert.deepEqual(calls[0].body, { class: "background" });
    },
  );
});

test("createKey and rotateKey reject an answer without a secret", async () => {
  await withFetch(
    () => json(rawKey),
    async () => {
      await assert.rejects(
        createKey(c, {
          name: "a",
          scopes: [],
          quotas: noQuota,
          requestClass: "interactive",
          expires: null,
        }),
        (e: AdminError) => e.code === "shape",
      );
      await assert.rejects(
        rotateKey(c, "k1"),
        (e: AdminError) => e.code === "shape",
      );
    },
  );
});

test("rotateKey POSTs to the encoded rotate route", async () => {
  await withFetch(
    () => json({ ...rawKey, secret: "new" }),
    async (calls) => {
      assert.equal((await rotateKey(c, "a/b")).secret, "new");
      assert.equal(
        calls[0].url,
        "http://localhost:8000/v1/yunshu/keys/a%2Fb/rotate",
      );
      assert.equal(calls[0].method, "POST");
    },
  );
});

test("patchKey PATCHes, cleans quotas, and fails on a non-key answer", async () => {
  await withFetch(
    () => json(rawKey),
    async (calls) => {
      const k = await patchKey(c, "k1", { enabled: false, quotas: noQuota });
      assert.equal(k.id, "k1");
      assert.equal(calls[0].method, "PATCH");
      assert.deepEqual(calls[0].body, {
        enabled: false,
        quotas: {
          requests_per_day: null,
          tokens_per_day: 100,
          max_concurrent: null,
        },
      });
    },
  );
  await withFetch(
    () => json({}),
    async () => {
      await assert.rejects(
        patchKey(c, "k1", {}),
        (e: AdminError) => e.code === "shape",
      );
    },
  );
});

test("deleteKey sends DELETE and raises on 404", async () => {
  await withFetch(
    () => json({ ok: true }),
    async (calls) => {
      await deleteKey(c, "k1");
      assert.equal(calls[0].method, "DELETE");
      assert.equal(calls[0].url, "http://localhost:8000/v1/yunshu/keys/k1");
    },
  );
  await withFetch(
    () => json({}, 404),
    async () => {
      await assert.rejects(
        deleteKey(c, "k1"),
        (e: AdminError) => e.unsupported,
      );
    },
  );
});

test("parseKeyProblem reads only a known reason with a path", () => {
  const problem = { reason: "missing", path: "/x/keys.json" };
  assert.deepEqual(parseKeyProblem({ data: [], problem }), problem);
  assert.equal(parseKeyProblem({ data: [], problem: null }), null);
  assert.equal(
    parseKeyProblem({ problem: { reason: "other", path: "p" } }),
    null,
  );
  assert.equal(parseKeyProblem({ problem: { reason: "missing" } }), null);
});

test("getKeyList returns the keys and the store problem", async () => {
  const problem = { reason: "unreadable", path: "/x/keys.json" };
  await withFetch(
    () => json({ data: [rawKey], problem }),
    async () => {
      const list = await getKeyList(c);
      assert.equal(list.keys[0].id, "k1");
      assert.deepEqual(list.problem, problem);
    },
  );
});
