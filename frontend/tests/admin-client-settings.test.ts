import assert from "node:assert/strict";
import test from "node:test";
import {
  AdminError,
  adminRequest,
  adminUrl,
  getCors,
  getService,
  manualCommand,
  openapiUrl,
  parseCors,
  parseService,
  patchConfig,
  patchCors,
  reloadModel,
  restartService,
} from "../src/admin-settings-api.ts";

const c = { baseUrl: "http://localhost:8000/v1/", token: " tok " };
type Call = {
  url: string;
  method: string;
  auth: string | null;
  ctype: string | null;
  body: unknown;
};

async function withFetch(
  answer: (call: Call) => Response,
  run: (calls: Call[]) => Promise<void>,
) {
  const real = globalThis.fetch;
  const calls: Call[] = [];
  globalThis.fetch = (async (url: string | URL, init?: RequestInit) => {
    const h = new Headers(init?.headers);
    const call: Call = {
      url: String(url),
      method: init?.method ?? "GET",
      auth: h.get("Authorization"),
      ctype: h.get("Content-Type"),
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

test("adminUrl and openapiUrl strip a trailing /v1 and slashes", () => {
  assert.equal(adminUrl(c, "/yunshu/x"), "http://localhost:8000/v1/yunshu/x");
  assert.equal(
    adminUrl({ baseUrl: " http://h:1 ", token: "" }, "/a"),
    "http://h:1/v1/a",
  );
  assert.equal(openapiUrl(c), "http://localhost:8000/openapi.json");
  assert.equal(
    openapiUrl({ baseUrl: "http://h:1/V1", token: "" }),
    "http://h:1/openapi.json",
  );
});

test("adminRequest sends method, trimmed bearer and JSON body", async () => {
  await withFetch(
    () => json({ ok: 1 }),
    async (calls) => {
      assert.deepEqual(await adminRequest(c, "POST", "/p", { a: 1 }), {
        ok: 1,
      });
      assert.equal(calls[0].auth, "Bearer tok");
      assert.equal(calls[0].ctype, "application/json");
      assert.deepEqual(calls[0].body, { a: 1 });
      await adminRequest(c, "GET", "/p");
      assert.equal(calls[1].ctype, null);
    },
  );
});

test("adminRequest maps status to AdminError with server detail code", async () => {
  await withFetch(
    () =>
      json({ detail: { code: "not_under_launchd", manual: "run it" } }, 409),
    async () => {
      await assert.rejects(
        adminRequest(c, "POST", "/p", {}),
        (e: AdminError) => {
          assert.equal(e.status, 409);
          assert.equal(e.code, "not_under_launchd");
          assert.equal(e.detail.manual, "run it");
          return true;
        },
      );
    },
  );
  await withFetch(
    () => new Response("<html>", { status: 502 }),
    async () => {
      await assert.rejects(
        adminRequest(c, "GET", "/p"),
        (e: AdminError) => e.status === 502 && e.code === "",
      );
    },
  );
});

test("adminRequest turns a fetch failure into a network AdminError, but rethrows aborts", async () => {
  const real = globalThis.fetch;
  globalThis.fetch = (async () => {
    throw new TypeError("down");
  }) as typeof fetch;
  try {
    await assert.rejects(
      adminRequest(c, "GET", "/p"),
      (e: AdminError) => e.status === 0 && e.code === "network",
    );
    const ac = new AbortController();
    ac.abort();
    await assert.rejects(
      adminRequest(c, "GET", "/p", undefined, ac.signal),
      TypeError,
    );
  } finally {
    globalThis.fetch = real;
  }
});

test("patchConfig sends the flags and parses the result; bad shape raises", async () => {
  await withFetch(
    () =>
      json({
        dry_run: true,
        results: { A: { status: "applied" }, B: { status: "weird" } },
        restart_required: true,
      }),
    async (calls) => {
      const r = await patchConfig(c, { A: 1 }, { dryRun: true });
      assert.equal(calls[0].method, "PATCH");
      assert.equal(calls[0].url, "http://localhost:8000/v1/yunshu/config");
      assert.deepEqual(calls[0].body, {
        settings: { A: 1 },
        dry_run: true,
        confirm_experimental: false,
      });
      assert.deepEqual(Object.keys(r.results), ["A"]);
      assert.equal(r.restartRequired, true);
    },
  );
  await withFetch(
    () => json({ nope: 1 }),
    async () => {
      await assert.rejects(
        patchConfig(c, {}),
        (e: AdminError) => e.code === "shape",
      );
    },
  );
});

test("parseService defaults CLI hints and rejects a record without a label", () => {
  assert.equal(parseService({ installed: true }), null);
  const s = parseService({ label: "l", pid: "x", uptime_s: 5, loaded: true })!;
  assert.equal(s.pid, null);
  assert.equal(s.uptimeS, 5);
  assert.equal(s.loaded, true);
  assert.equal(s.cli.restart, "yunshu service restart");
});

test("getService GETs the service route and raises on a bad shape", async () => {
  await withFetch(
    () => json({ label: "x" }),
    async (calls) => {
      assert.equal((await getService(c)).label, "x");
      assert.equal(calls[0].url, "http://localhost:8000/v1/yunshu/service");
    },
  );
  await withFetch(
    () => json([]),
    async () => {
      await assert.rejects(
        getService(c),
        (e: AdminError) => e.code === "shape",
      );
    },
  );
});

test("restartService confirms and reads the drain info; 409 carries the manual command", async () => {
  await withFetch(
    () => json({ active_requests: 2, drain_timeout_s: 30 }),
    async (calls) => {
      assert.deepEqual(await restartService(c), {
        activeRequests: 2,
        drainTimeoutS: 30,
      });
      assert.deepEqual(calls[0].body, { confirm: true });
      assert.equal(
        calls[0].url,
        "http://localhost:8000/v1/yunshu/service/restart",
      );
    },
  );
  await withFetch(
    () => json({ detail: { manual: "run it by hand" } }, 409),
    async () => {
      await assert.rejects(restartService(c), (e: unknown) => {
        assert.equal(manualCommand(e), "run it by hand");
        return e instanceof AdminError && e.status === 409;
      });
    },
  );
});

test("manualCommand is null for foreign errors and a missing command", () => {
  assert.equal(manualCommand(new Error("x")), null);
  assert.equal(manualCommand(new AdminError(409, "", "m", {})), null);
  assert.equal(
    manualCommand(new AdminError(409, "", "m", { manual: 3 })),
    null,
  );
});

test("parseCors filters non-strings and defaults source", () => {
  assert.equal(parseCors({ origins: "x" }), null);
  const p = parseCors({
    origins: ["http://a", 1],
    wildcard: true,
    request_origin_allowed: false,
  })!;
  assert.deepEqual(p.origins, ["http://a"]);
  assert.equal(p.wildcard, true);
  assert.equal(p.source, "default");
  assert.equal(p.requestOriginAllowed, false);
  assert.equal(p.requestOrigin, null);
});

test("getCors and patchCors hit /yunshu/cors; bad shape raises", async () => {
  await withFetch(
    () => json({ origins: ["http://a"] }),
    async (calls) => {
      assert.deepEqual((await getCors(c)).origins, ["http://a"]);
      assert.equal(calls[0].method, "GET");
      await patchCors(c, null, true);
      assert.equal(calls[1].method, "PATCH");
      assert.deepEqual(calls[1].body, {
        origins: null,
        allow_any_origin: true,
      });
      await patchCors(c, ["http://b"]);
      assert.deepEqual(calls[2].body, {
        origins: ["http://b"],
        allow_any_origin: false,
      });
    },
  );
  await withFetch(
    () => json({}),
    async () => {
      await assert.rejects(getCors(c), (e: AdminError) => e.code === "shape");
      await assert.rejects(
        patchCors(c, []),
        (e: AdminError) => e.code === "shape",
      );
    },
  );
});

test("reloadModel POSTs to the encoded reload route and raises on 404", async () => {
  await withFetch(
    () => json({}),
    async (calls) => {
      await reloadModel(c, "org/m 1");
      assert.equal(calls[0].method, "POST");
      assert.equal(
        calls[0].url,
        "http://localhost:8000/v1/yunshu/models/org%2Fm%201/reload",
      );
    },
  );
  await withFetch(
    () => json({}, 404),
    async () => {
      await assert.rejects(
        reloadModel(c, "m"),
        (e: AdminError) => e.unsupported,
      );
    },
  );
});
