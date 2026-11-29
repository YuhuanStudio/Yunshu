import assert from "node:assert/strict";
import test from "node:test";
import { breadcrumbTrail } from "../src/breadcrumb.ts";
import { PARENT, SETTINGS_SECTIONS, type Page } from "../src/route.ts";

const names = { doc: "Install", model: (id: string) => `model ${id}` };

test("every settings sub-tab reads as its tab name, never the raw route id", () => {
  for (const section of SETTINGS_SECTIONS) {
    const trail = breadcrumbTrail("settings", section, names);
    assert.equal(trail.length, 2, section);
    assert.equal(trail[0].href, "#/settings");
    assert.notEqual(trail[1].label, section, `raw id for ${section}`);
    assert.doesNotMatch(trail[1].label, /^settings\.nav\./);
  }
});

test("a page that lives under another shows its parent as a link", () => {
  for (const [page, parent] of Object.entries(PARENT)) {
    const trail = breadcrumbTrail(page as Page, null, names);
    assert.equal(trail.length, 2, page);
    assert.equal(trail[0].href, `#/${parent}`);
    assert.equal(trail[1].href, undefined, "the current page is not a link");
  }
});

test("model and doc pages end on the display name", () => {
  const model = breadcrumbTrail("models", "org/x", names);
  assert.deepEqual(model.map((c) => c.label).slice(1), ["model org/x"]);
  assert.equal(breadcrumbTrail("docs", "a/b", names)[1].label, "Install");
  assert.equal(
    breadcrumbTrail("docs", "a/b", { ...names, doc: null })[1].label,
    "…",
  );
});

test("a settings route with an unknown section stays on the page crumb", () => {
  assert.equal(breadcrumbTrail("settings", "nope", names).length, 1);
});
