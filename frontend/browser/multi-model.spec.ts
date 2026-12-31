import { expect, test, type Locator, type Page } from "@playwright/test";

type Json = Record<string, unknown>;
const GiB = 2 ** 30;

// What the engine's model_identity reports for two of the fixture models (display name, developer, modalities).
const IDENTITY: Record<string, Json> = {
  "org/llm-small": {
    display_name: "Llama Small",
    developer: "Meta",
    input_modalities: ["text"],
    output_modalities: ["text"],
  },
  "org/vlm-small": {
    display_name: "Gemma Vision Small",
    developer: "Google",
    input_modalities: ["text", "image", "audio"],
    output_modalities: ["text"],
  },
};

const model = (
  id: string,
  kind: string,
  modality: string,
  rates: Json,
  mem: number,
  active = 0,
): Json => ({
  id,
  kind,
  loaded: true,
  loading: false,
  pinned: false,
  size_gb: mem,
  ...(IDENTITY[id] ?? {}),
  memory: {
    weights_bytes: mem * GiB,
    total_bytes: mem * GiB,
    weights_estimated: false,
    apc_bytes: null,
    kv_bytes: null,
  },
  activity: {
    modality,
    active,
    window_s: 60,
    requests: 4,
    total_requests: 40,
    last_t: 1,
    rates,
    by_modality: {},
    totals: {},
  },
});

const MODELS = [
  model(
    "org/llm-small",
    "llm",
    "text",
    { decode_tps: 88.5, prefill_tps: 1200, ttft_p50_ms: 95 },
    1.7,
    2,
  ),
  model(
    "org/vlm-small",
    "vlm",
    "text",
    { decode_tps: 51, prefill_tps: 640, ttft_p50_ms: 310 },
    3.3,
  ),
  model(
    "org/embed-small",
    "embedding",
    "embedding",
    { items_per_s: 412.5, tokens_per_s: 5200 },
    1.1,
  ),
  model(
    "org/asr-small",
    "asr",
    "asr",
    { realtime_factor: 24.1, audio_s: 62 },
    0.5,
  ),
  model(
    "org/tts-small",
    "tts",
    "tts",
    { chars_per_s: 310, realtime_factor: 7.2, audio_s: 16 },
    0.4,
    1,
  ),
  model(
    "org/image-small",
    "image_gen",
    "image",
    { steps_per_s: 3.5, s_per_image: 1.14, images: 3 },
    6,
  ),
];

function status(): Json {
  return {
    object: "yunshu.status",
    version: "fixture-1.0",
    state: "running",
    uptime_s: 500,
    load_error: null,
    models: MODELS,
    memory: { active_gb: 13, cache_gb: 1, peak_gb: 14, total_gb: 128 },
    requests: {
      active: 3,
      queued: 0,
      prefill: 0,
      decode: 2,
      items: [
        {
          request_id: "r1",
          phase: "decode",
          elapsed_s: 1.2,
          model: "org/llm-small",
          completion_tokens: 20,
        },
        {
          request_id: "r2",
          phase: "running",
          elapsed_s: 0.4,
          model: "org/tts-small",
          modality: "tts",
        },
      ],
    },
    last: null,
    throughput: {
      window_s: 60,
      requests: 6,
      prompt_tokens: 1,
      completion_tokens: 1,
      live_decode_tps: 60,
      cold_prefill_tps: 800,
      window_decode_tps: 48,
    },
  };
}

const recent = (): Json => ({
  object: "list",
  count: 3,
  capacity: 512,
  dropped: 0,
  missed: 0,
  boot_id: "b",
  latest_seq: 3,
  data: [
    {
      request_id: "e1",
      t: Date.now() / 1000 - 5,
      seq: 3,
      model: "org/embed-small",
      path: "/v1/embeddings",
      status: 200,
      modality: "embedding",
      items: 32,
      duration_s: 0.08,
      prompt_tokens: 640,
      completion_tokens: 0,
      cached_tokens: 0,
      offsets_ms: { done: 80 },
    },
    {
      request_id: "a1",
      t: Date.now() / 1000 - 20,
      seq: 2,
      model: "org/asr-small",
      path: "/v1/audio/transcriptions",
      status: 200,
      modality: "asr",
      audio_s: 10,
      duration_s: 0.4,
      prompt_tokens: 0,
      completion_tokens: 0,
      cached_tokens: 0,
      offsets_ms: { done: 400 },
    },
    {
      request_id: "c1",
      t: Date.now() / 1000 - 30,
      seq: 1,
      model: "org/llm-small",
      path: "/v1/chat/completions",
      status: 200,
      prompt_tokens: 100,
      completion_tokens: 40,
      cached_tokens: 0,
      ttft_ms: 90,
      decode_tps: 80,
      offsets_ms: { done: 700 },
    },
  ],
});

async function install(page: Page) {
  await page.route("**/v1/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/v1/yunshu/status") return route.fulfill({ json: status() });
    if (path === "/v1/yunshu/requests/recent")
      return route.fulfill({ json: recent() });
    if (path === "/v1/yunshu/cache/tiers")
      return route.fulfill({
        json: {
          enabled: true,
          caches: [
            {
              model: "org/llm-small",
              tiers: [
                {
                  name: "ram",
                  used_bytes: 1e9,
                  cap_bytes: 8e9,
                  entries: 3,
                  hits: 4,
                },
              ],
              lookups: { hit: 4, miss: 1, by_tier: { ram: 4 } },
              entries: [],
            },
          ],
        },
      });
    return route.fulfill({ status: 404, json: { detail: "fixture" } });
  });
  await page.addInitScript(() =>
    localStorage.setItem("yunshu.console.locale", "en"),
  );
}

test("the overview shows a card for every loaded model, each in its own unit", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/overview");
  const cards = page.getByTestId("model-cards");
  await expect(cards.locator("[data-testid^=model-card-]")).toHaveCount(
    MODELS.length,
  );
  const rate = (id: string, key: string) =>
    page.getByTestId(`model-card-${id}`).locator(`[data-rate=${key}]`);
  await expect(rate("org/llm-small", "decode_tps")).toContainText("88.5");
  await expect(rate("org/embed-small", "items_per_s")).toContainText("412.5");
  await expect(rate("org/asr-small", "realtime_factor")).toContainText("24.1");
  await expect(rate("org/tts-small", "chars_per_s")).toContainText("310");
  await expect(rate("org/image-small", "steps_per_s")).toContainText("3.5");
  // memory of each model, not one shared figure
  await expect(
    page.getByTestId("model-card-org/image-small").getByTestId("model-memory"),
  ).toContainText("6");
  await expect(
    page.getByTestId("model-card-org/asr-small").getByTestId("model-memory"),
  ).toContainText("512");
});

test("a model card unloads from the overview: the Models page asks first, then nothing is unloaded without the answer", async ({
  page,
}) => {
  await install(page);
  const unloads: Json[] = [];
  await page.route("**/v1/models/unload", (route) => {
    unloads.push(route.request().postDataJSON());
    return route.fulfill({ json: { status: "unloaded" } });
  });
  await page.goto("/console/#/overview");
  const card = page.getByTestId("model-card-org/llm-small");
  await card.getByTestId("model-act-unload").click();
  await expect(page).toHaveURL(/#\/models$/);
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("org/llm-small");
  expect(unloads).toEqual([]);
  await dialog.getByRole("button", { name: "Keep model" }).click();
  await expect(dialog).toHaveCount(0);
  expect(unloads).toEqual([]);
});

test("the model chart has a chip per model and takes a model off and back", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/overview");
  const chip = page.getByTestId("model-chip-org/tts-small");
  await expect(chip).toHaveAttribute("aria-pressed", "true");
  await chip.click();
  await expect(chip).toHaveAttribute("aria-pressed", "false");
  await expect(
    page.getByTestId("models-chart").locator("[data-testid^=model-chip-]"),
  ).toHaveCount(MODELS.length);
  await chip.click();
  await expect(chip).toHaveAttribute("aria-pressed", "true");
});

test("the models list and the detail page show each model's live rate", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/models");
  await expect(
    page.getByTestId("model-activity-cell").locator("visible=true"),
  ).toHaveCount(MODELS.length);
  await page.goto("/console/#/models/org%2Fembed-small");
  await expect(page.getByTestId("stat-items_per_s")).toContainText("412.5");
});

test("requests of other modalities show what they measured and filter by several models", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/requests");
  await page
    .getByRole("tab", { name: /finished|complete|已完成/i })
    .first()
    .click()
    .catch(() => undefined);
  await expect(
    page.getByTestId("request-units").filter({ hasText: "32 items" }),
  ).toHaveCount(1);
  await expect(
    page.getByTestId("request-units").filter({ hasText: /^10(\.0)? s audio/ }),
  ).toHaveCount(1);
  // pick the audio model in the model picker: only its rows stay
  await page
    .getByTestId("request-model-filter")
    .getByRole("button")
    .first()
    .click();
  await page.getByRole("option", { name: /asr-small/ }).click();
  await page.keyboard.press("Escape");
  await expect(
    page.getByTestId("request-units").filter({ hasText: "32 items" }),
  ).toHaveCount(0);
  await expect(
    page.getByTestId("request-units").filter({ hasText: /^10(\.0)? s audio/ }),
  ).toHaveCount(1);
});

test("the status band counts every loaded model, not the first one only", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/overview");
  await expect(page.getByTestId("status-band")).toContainText(
    `+${MODELS.length - 1}`,
  );
});

test("an ASR model's page has no speculative decoding, expert streaming, prefix cache or KV rows", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/models/org%2Fasr-small");
  // the run plan is behind a disclosure on the calm page
  await page.getByTestId("model-plan-disclosure").getByRole("button").click();
  const profile = page.getByTestId("model-profile");
  await expect(profile).toContainText("Weight quantization");
  await expect(profile).not.toContainText("Speculative decoding");
  await expect(profile).not.toContainText("Expert streaming");
  await expect(profile).not.toContainText("Prefix cache");
  await expect(page.getByTestId("engine-options")).toHaveCount(0);
  // a text model keeps them
  await page.goto("/console/#/models/org%2Fllm-small");
  // the page instance stays mounted across the hash change, so the disclosure is still open
  const plan = page.getByTestId("model-plan-disclosure").getByRole("button");
  if ((await plan.getAttribute("aria-expanded")) !== "true") await plan.click();
  await expect(page.getByTestId("model-profile")).toContainText(
    "Speculative decoding",
  );
  await expect(page.getByTestId("engine-options")).toBeVisible();
});

test("with several models loaded the overview shows them under the live card, not at the bottom", async ({
  page,
}) => {
  await install(page);
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/console/#/overview");
  const cards = page.getByTestId("model-cards");
  await expect(cards).toBeVisible();
  const top = await cards.evaluate((el) => el.getBoundingClientRect().top);
  expect(top).toBeLessThan(1500);
});

test("the cache page names the loaded models that keep no prefix cache", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/cache");
  const note = page.getByTestId("cache-no-prefix");
  await expect(note).toBeVisible();
  for (const id of ["org/asr-small", "org/tts-small", "org/image-small"])
    await expect(note).toContainText(id.split("/")[1]);
  await expect(note).not.toContainText("llm-small");
  // each says why, in its own terms
  await expect(note).toContainText("Transcription: each request is new audio");
  await expect(note).toContainText("Speech synthesis");
  await expect(note.getByTestId("cache-no-prefix-row")).toHaveCount(4);
});

test("the models table says how each model is kept, and its activity cell does not repeat the size", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/models");
  const row = page.getByRole("row").filter({ hasText: "asr-small" }).first();
  await expect(row).not.toContainText("Released in");
  await expect(
    row.getByTestId("model-activity-cell").first(),
  ).not.toContainText("MB");
  await expect(
    row.getByTestId("model-activity-cell").first(),
  ).not.toContainText("GB");
});

test("the headline row is labelled as text models when other modalities are loaded", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/overview");
  await expect(page.getByTestId("stats-scope")).toContainText(
    "text and vision models only",
  );
  // the caption sits above the cards, not on them
  const gap = await page.evaluate(() => {
    const c = document
      .querySelector('[data-testid="stats-scope"]')!
      .getBoundingClientRect();
    const g = document
      .querySelector('[data-testid="overview-stats"]')!
      .getBoundingClientRect();
    return g.top - c.bottom;
  });
  expect(gap).toBeGreaterThanOrEqual(0);
});

test("the Performance section carries the per-model chart", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/overview");
  await expect(page.getByTestId("models-chart")).toBeVisible();
  await expect(
    page.getByTestId("models-chart").locator("[data-testid^=model-chip-]"),
  ).toHaveCount(MODELS.length);
});

test("a library row opens the model page, whose header is the display name large with the id under it", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/models");
  await page.getByRole("link", { name: "Gemma Vision Small" }).first().click();
  await expect(page).toHaveURL(/#\/models\/org%2Fvlm-small/);
  const title = page.getByRole("heading", {
    level: 1,
    name: /Gemma Vision Small/,
  });
  await expect(title).toBeVisible();
  // the id is the small copyable badge under the name, never the title
  await expect(page.getByTestId("model-header")).toContainText("org/vlm-small");
  await expect(title).not.toContainText("org/vlm-small");
  // what it takes in and gives out is read from the engine's modality lists: In chips -> Out chips in the quick facts
  const inChips = page
    .getByTestId("model-facts")
    .getByRole("group", { name: "In" });
  await expect(inChips).toContainText("Text");
  await expect(inChips).toContainText("Image");
  await expect(inChips).toContainText("Audio");
  await expect(
    page.getByTestId("model-facts").getByRole("group", { name: "Out" }),
  ).toContainText("Text");
  // one scrolling page: no tab strip
  await expect(page.getByRole("button", { name: "Capabilities" })).toHaveCount(
    0,
  );
  await expect(
    page.getByRole("navigation", { name: "Model sections" }),
  ).toHaveCount(0);
});

test("every model list shows the display name, not the id, as the name", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/models");
  await expect(
    page.getByRole("link", { name: "Llama Small" }).first(),
  ).toBeVisible();
  await page.goto("/console/#/overview");
  await expect(page.getByTestId("model-card-org/llm-small")).toContainText(
    "Llama Small",
  );
});

test("the requests model filter is a searchable multi-select picker with the id under each name", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/requests");
  await page
    .getByTestId("request-model-filter")
    .getByRole("button")
    .first()
    .click();
  await expect(page.getByRole("option", { name: /Llama Small/ })).toContainText(
    "org/llm-small",
  );
  await page.getByPlaceholder("Search name or ID").fill("gemma");
  await expect(page.getByRole("option")).toHaveCount(1);
});

test("the model page keeps a quick-facts column beside the sections, with no second copy of the entity", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await install(page);
  await page.goto("/console/#/models/org%2Fllm-small");
  const facts = page.getByTestId("model-facts");
  await expect(facts).toBeVisible();
  await expect(facts).toContainText("Modalities");
  // the header carries the entity (developer, name, id); the column does not repeat them
  await expect(page.getByTestId("model-header")).toContainText("Meta");
  await expect(facts).not.toContainText("Meta");
  await expect(facts).not.toContainText("Llama Small");
  await expect(facts).not.toContainText("org/llm-small");
  // the header has no state line (Yunxin's has none); the column's first row says it
  await expect(facts.getByText("Status", { exact: true })).toHaveCount(1);
  const box = await facts.boundingBox();
  expect(box?.width).toBeGreaterThan(200);
  expect(box?.width).toBeLessThan(300);
  // one h1: the model's name
  await expect(page.getByRole("heading", { level: 1 })).toHaveCount(1);
});

test("the Performance section and the recent-requests table show the model's own requests, newest first", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/models/org%2Fllm-small");
  const stats = page.getByTestId("model-performance");
  await expect(stats).toBeVisible();
  await expect(stats.getByTestId("stat-decode_tps")).toContainText("tok/s");
  const live = page.getByTestId("model-live");
  await expect(live).toBeVisible();
  const rows = live.getByTestId("model-recent-row");
  await expect(rows).toHaveCount(1);
  await expect(rows.first()).toContainText("80 tok/s");
  await expect(rows.first()).toContainText("90 ms");
  // another model's request is not listed here
  await expect(live.getByText("32", { exact: true })).toHaveCount(0);
  await expect(page.getByTestId("model-memory-parts")).toContainText("Weights");
});

test("Pin in memory pins the model and a pinned model offers to release the pin", async ({
  page,
}) => {
  await install(page);
  const bodies: Json[] = [];
  await page.route("**/v1/models/load", (route) => {
    bodies.push(route.request().postDataJSON());
    return route.fulfill({ json: { status: "loaded" } });
  });
  await page.goto("/console/#/models/org%2Fllm-small");
  await page
    .getByTestId("model-header")
    .getByRole("button", { name: "Pin in memory" })
    .click();
  await expect.poll(() => bodies.length).toBe(1);
  expect(bodies[0]).toEqual({ model: "org/llm-small", pin: true });

  const first = MODELS[0] as Json;
  first.pinned = true;
  try {
    await page.goto("/console/#/models/org%2Fvlm-small");
    await page.goto("/console/#/models/org%2Fllm-small");
    const facts = page.getByTestId("model-facts");
    await expect(facts).toContainText("Pinned");
    await page
      .getByTestId("model-header")
      .getByRole("button", { name: "Release the pin" })
      .click();
    await expect.poll(() => bodies.length).toBe(2);
    expect(bodies[1]).toEqual({ model: "org/llm-small", pin: false });
  } finally {
    first.pinned = false;
  }
});

test("the model page is one scrolling page: header, then Performance, Live trend, Memory, Recent requests, Capabilities and Model card in order, the quick facts beside them", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await install(page);
  await page.goto("/console/#/models/org%2Fllm-small");
  // the only tabs are the engine's own row: the page has none
  await expect(page.locator(".nav-tab")).toHaveCount(0);
  const heads = page.locator(
    "main section[data-testid^=model-] > div:first-child h2",
  );
  await expect(heads).toHaveText([
    "Performance",
    "Live trend",
    "Memory",
    "Recent requests",
    "Capabilities & optimizations",
    "Model card",
  ]);
  // the action row: a primary "Try in Playground" first, then the outline actions
  const header = page.getByTestId("model-header");
  await expect(
    header.getByRole("button", { name: /Try in chat/ }),
  ).toBeVisible();
  await expect(header.getByRole("button", { name: "Unload" })).toBeVisible();
  // engine-wide memory (holders, admission) is not on the one-model page: only a link to it
  await expect(page.getByTestId("memory-ledger")).toHaveCount(0);
  await expect(page.getByTestId("engine-memory-link")).toHaveAttribute(
    "href",
    "#/diagnostics",
  );
  // the quick facts stay beside the sections: same top as the first section, 300 px wide
  const aside = await page.getByTestId("model-facts").boundingBox();
  const first = await page.getByTestId("model-performance").boundingBox();
  expect(aside!.x).toBeGreaterThan(first!.x + first!.width);
});

test("quick facts show modalities as In chips, an arrow, then Out chips", async ({
  page,
}) => {
  await install(page);
  await page.goto("/console/#/models/org%2Fvlm-small");
  const facts = page.getByTestId("model-facts");
  await expect(facts.getByRole("group", { name: "In" })).toContainText("Image");
  await expect(facts.getByRole("group", { name: "Out" })).toContainText("Text");
  await expect(facts).toContainText("→");
});

test("quick facts end with the capability chips from the model card's yunshu block (vision, tools, reasoning)", async ({
  page,
}) => {
  await install(page);
  await page.route("**/v1/models/org%2Fllm-small", (route) =>
    route.fulfill({
      json: {
        id: "org/llm-small",
        yunshu: {
          capability_tags: [
            "chat",
            "tools",
            "tool_use",
            "vision",
            "thinking",
            "reasoning",
          ],
        },
      },
    }),
  );
  await page.goto("/console/#/models/org%2Fllm-small");
  const facts = page.getByTestId("model-facts");
  await expect(facts.getByText("Capabilities", { exact: true })).toBeVisible();
  for (const name of ["Vision", "Function Calling", "Thinking"])
    await expect(facts.getByText(name, { exact: true })).toBeVisible();
});

test("an omni model whose voice is not served yet shows its voice and says so", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await install(page);
  const id = "MiniCPM-o-5_5-4bit";
  await page.route(`**/v1/models/${id}*`, (route) =>
    route.fulfill({
      json: {
        id,
        yunshu: {
          kind: "omni",
          parameters: 35.94e9,
          dtype: "bf16",
          context: { length: 262144 },
          quantization: {
            bits: 4,
            group_size: 64,
            weights_by_bits: { "4": 33.62e9, "8": 1.02e9 },
          },
          origin: {
            license: "apache-2.0",
            base_model: ["openbmb/MiniCPM-o-5_5"],
            languages: ["en", "zh"],
          },
        },
      },
    }),
  );
  // the registry's row: the kind it loads as, no speech, not loaded
  await page.route("**/v1/yunshu/status*", (route) => {
    const own = {
      ...model(id, "vlm", "text", {}, 21),
      display_name: "MiniCPM-o 5.5",
      developer: "OpenBMB",
      loaded: false,
      card_kind: "omni",
      input_modalities: ["text", "image", "audio", "video"],
      output_modalities: ["text"],
      checkpoint_modalities: {
        input: ["text", "image", "audio", "video"],
        output: ["text", "audio"],
        full_duplex: true,
        not_served: ["audio output", "full duplex"],
      },
      support: { tier: "not_supported", label: "x" },
    };
    const all = status();
    return route.fulfill({ json: { ...all, models: [...MODELS, own] } });
  });
  await page.goto(`/console/#/models/${id}`);
  await expect(
    page.getByRole("heading", { level: 1, name: "MiniCPM-o 5.5" }),
  ).toBeVisible();
  await expect(page.getByTestId("model-header")).toContainText("OpenBMB");
  const facts = page.getByTestId("model-facts");
  await expect(facts).toContainText("Omni");
  const out = facts.getByRole("group", { name: "Out" });
  await expect(out).toContainText("Text");
  await expect(out).toContainText("Audio");
  await expect(out).toContainText("Full duplex");
  await expect(facts).toContainText("the engine does not serve it yet");
  await expect(facts).toContainText(
    "cannot load this model's architecture yet",
  );
  await expect(facts).toContainText("36B");
  await expect(facts).toContainText("4 / 8");
  await expect(facts).toContainText("apache-2.0");
  await expect(facts).toContainText("openbmb/MiniCPM-o-5_5");
  await expect(facts).toContainText("en, zh");
  if (process.env.SHOT) await page.waitForTimeout(900);
  if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT });
});
