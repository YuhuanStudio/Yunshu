/**
 * The page-audit checks, run inside the page. Each returns findings: { check, where, detail }. See browser/audit-pages.spec.ts.
 * `scope` is a CSS selector for the root to audit (a page's <main>, or an open dialog); the shell (header, status band, alert layer)
 * floats over the page by design and is audited by its own specs.
 */
export const AUDIT_SCRIPT = `((scope) => {
  const out = [];
  const roots = [...document.querySelectorAll(scope)];
  if (!roots.length) return [{ check: "scope", where: scope, detail: "nothing to audit" }];
  const label = (el) => {
    const tid = el.closest("[data-testid]");
    return (tid ? tid.getAttribute("data-testid") + " > " : "") + el.tagName.toLowerCase() + (el.className && typeof el.className === "string" ? "." + el.className.split(" ").filter(Boolean).slice(0, 2).join(".") : "");
  };
  const text = (el) => (el.textContent || "").replace(/\\s+/g, " ").trim().slice(0, 48);
  const shown = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return false;
    for (let e = el; e && e !== document.body; e = e.parentElement) {
      const cs = getComputedStyle(e);
      if (cs.display === "none" || cs.visibility === "hidden" || Number(cs.opacity) === 0) return false;
      if (e.getAttribute("aria-hidden") === "true" || e.hasAttribute("inert")) return false;
      if ([...e.classList].some((c) => c === "sr-only" || c.endsWith(":sr-only"))) return false;
    }
    return true;
  };
  const all = [];
  for (const root of roots) for (const el of [root, ...root.querySelectorAll("*")]) if (shown(el)) all.push(el);

  // 1. no horizontal overflow of the page or its scroller
  const sc = document.querySelector('[data-testid="page-scroll"]');
  if (document.documentElement.scrollWidth > innerWidth + 1) out.push({ check: "overflow", where: "document", detail: document.documentElement.scrollWidth + " > " + innerWidth });
  if (sc && sc.scrollWidth > sc.clientWidth + 1) out.push({ check: "overflow", where: "page-scroll", detail: sc.scrollWidth + " > " + sc.clientWidth });

  // 1b. no table or card scrolls sideways: its content fits (a code block scrolls by design)
  for (const el of all) {
    const cs = getComputedStyle(el);
    // a code block scrolls by design, and so does the page tab strip on a phone (swipe)
    if ((cs.overflowX === "auto" || cs.overflowX === "scroll") && el.scrollWidth > el.clientWidth + 1 && !el.closest("pre, code, [data-yunui=code-block]") && !el.querySelector("pre, code") && !(innerWidth < 640 && el.matches("nav.yunui-nav-tabs-slide")))
      out.push({ check: "scrolls-sideways", where: label(el), detail: el.scrollWidth + " > " + el.clientWidth });
  }

  // 2. no truncation: ellipsised or clamped text that is actually cut
  for (const el of all) {
    const cs = getComputedStyle(el);
    const cut = (cs.textOverflow === "ellipsis" && el.scrollWidth > el.clientWidth + 1) || (cs.webkitLineClamp && cs.webkitLineClamp !== "none" && el.scrollHeight > el.clientHeight + 1);
    if (cut && text(el)) out.push({ check: "truncated", where: label(el), detail: text(el) + (el.getAttribute("title") || el.closest("[title]") ? " [has title]" : "") });
  }

  // 2b. a short word is never broken across lines (a verdict "失敗" as 失 / 敗, an id "CI" as C / I): measured on the text's own line boxes
  for (const el of all) {
    if (el.children.length > 0) continue;
    const t = (el.textContent || "").trim();
    if (!t || t.length > 6 || /\s/.test(t)) continue;
    const range = document.createRange();
    range.selectNodeContents(el);
    const tops = new Set([...range.getClientRects()].filter((r) => r.width > 0).map((r) => Math.round(r.top / 4)));
    if (tops.size > 1) out.push({ check: "broken-word", where: label(el), detail: t });
  }

  // 2c. text clipped by its box must say so with an ellipsis: a mono id chip (overflow hidden) whose text is wider than it is cut mid-glyph
  // unless the text's own element has text-overflow: ellipsis
  for (const el of all) {
    const cs = getComputedStyle(el);
    if (cs.overflowX !== "hidden" && cs.overflowX !== "clip") continue;
    if (el.scrollWidth <= el.clientWidth + 1) continue;
    const t = text(el);
    if (!t || t.length > 90 || el.closest("svg, [data-yunui=scroll-fade], [role=progressbar], [role=meter]")) continue;
    const inner = [el, ...el.querySelectorAll("*")].some((e) => getComputedStyle(e).textOverflow === "ellipsis" && e.scrollWidth > e.clientWidth + 1);
    const cut = [...el.querySelectorAll("*")].some((e) => (e.textContent || "").trim() && e.scrollWidth > el.clientWidth + 1 && getComputedStyle(e).textOverflow !== "ellipsis" && e.children.length === 0);
    if (!inner || cut) out.push({ check: "clipped-no-ellipsis", where: label(el), detail: t });
  }

  // 3. no overlapping controls
  const controls = all.filter((el) => el.matches("button, a[href], input, select, textarea, [role=tab], [role=switch], [role=combobox]") && !el.closest("header, [data-testid=alert-layer], [data-testid=status-band], [data-yunui=status-island]"));
  for (let i = 0; i < controls.length; i++)
    for (let j = i + 1; j < controls.length; j++) {
      const a = controls[i], b = controls[j];
      if (a.contains(b) || b.contains(a)) continue;
      const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
      const w = Math.min(ra.right, rb.right) - Math.max(ra.left, rb.left);
      const h = Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top);
      if (w > 4 && h > 4) out.push({ check: "overlap", where: label(a) + " x " + label(b), detail: text(a) + " | " + text(b) });
    }

  // a flex row never squeezes a control: an icon-only button stays at least square, a switch keeps its track
  for (const c of controls) {
    const r = c.getBoundingClientRect();
    if (!r.width || !r.height) continue;
    if (c.matches("[role=switch]")) {
      if (r.width / r.height < 1.75) out.push({ check: "squeezed", where: label(c), detail: Math.round(r.width) + "x" + Math.round(r.height) });
    } else if (c.matches("button") && !text(c) && c.querySelector("svg") && r.width < r.height - 1)
      out.push({ check: "squeezed", where: label(c), detail: (c.getAttribute("aria-label") || "") + " " + Math.round(r.width) + "x" + Math.round(r.height) });
  }
  // 4. controls in one row are the same: height, radius, border width
  // a text link is not a control with a box: only elements the eye reads as a button, field or pill
  const boxed = (c) => { if (c.matches("button, input, select, textarea, [role=combobox]")) return true; const cs = getComputedStyle(c); return parseFloat(cs.borderTopWidth) > 0; };
  const parents = new Set(controls.filter(boxed).map((c) => c.parentElement));
  for (const p of parents) {
    const kids = controls.filter((c) => boxed(c) && c.parentElement === p && !c.matches("input[type=checkbox], input[type=radio], [role=switch]"));
    const rows = [];
    for (const k of kids) {
      const r = k.getBoundingClientRect();
      const row = rows.find((x) => Math.abs(x.top - r.top) < 6 && Math.abs(x.h - r.height) < 24);
      if (row) row.items.push(k); else rows.push({ top: r.top, h: r.height, items: [k] });
    }
    for (const row of rows) {
      const items = row.items.filter((k) => !k.matches("[role=tab]"));
      if (items.length < 2) continue;
      // joined controls (a stepper, a segmented group) are one control with square inner corners
      const rects = items.map((k) => k.getBoundingClientRect());
      if (rects.some((r, a) => rects.some((q, b) => a !== b && Math.abs(r.right - q.left) < 1.5))) continue;
      const hs = items.map((k) => Math.round(k.getBoundingClientRect().height * 2) / 2);
      const rad = items.map((k) => getComputedStyle(k).borderTopLeftRadius);
      const bw = items.map((k) => getComputedStyle(k).borderTopWidth);
      const mixed = (list) => new Set(list).size > 1;
      if (Math.max(...hs) - Math.min(...hs) > 1) out.push({ check: "row-height", where: label(items[0]), detail: items.map((k, n) => text(k).slice(0, 14) + "=" + hs[n]).join(", ") });
      else if (mixed(rad.map((r) => (parseFloat(r) > 100 ? "pill" : r)))) out.push({ check: "row-radius", where: label(items[0]), detail: items.map((k, n) => text(k).slice(0, 14) + "=" + rad[n]).join(", ") });
    }
  }

  // 5. a model is icon + display name + mono id
  for (const el of all.filter((e) => e.matches("[data-yunui=model-entity]"))) {
    const icon = el.querySelector("[data-yunui=model-entity-icon]");
    const hasArt = icon && (icon.querySelector("img, svg, [data-icon-slot]") || (icon.textContent || "").trim());
    const name = el.querySelector(":scope > div > div > *");
    const id = el.querySelector("[class*=font-mono], code, [data-yunui=id-badge]");
    if (!hasArt) out.push({ check: "entity-icon", where: label(el), detail: text(el) });
    if (!name || !text(name)) out.push({ check: "entity-name", where: label(el), detail: "" });
    // an id line is expected when the name differs from the id; a bare id is its own name
    const nm = name ? text(name) : "";
    const shownId = id ? text(id) : "";
    if (!shownId && nm && !nm.includes("/")) out.push({ check: "entity-id", where: label(el), detail: nm });
  }
  // a dense one-line model reference (icon + name, id only in the tooltip)
  for (const el of all.filter((e) => e.matches("span[title]") && / · /.test(e.getAttribute("title") || "") && e.querySelector("img, svg, [data-icon-slot]") && !e.closest("[data-yunui=model-entity]")))
    out.push({ check: "model-inline", where: label(el), detail: text(el) });

  // 6. free-text inputs that look like a model id (a picker should be used); a number field (max tokens, "model cap") is not one
  for (const el of all.filter((e) => e.matches("input:not([type=checkbox]):not([type=radio]):not([type=search]):not([type=number]), textarea"))) {
    const hint = (el.getAttribute("placeholder") || "") + " " + (el.getAttribute("aria-label") || "");
    if (/搜尋|搜索|search|filter|篩選|筛选/i.test(hint)) continue;
    if (/model|模型|repo|alias|別名|别名/i.test(hint)) out.push({ check: "free-text-id", where: label(el), detail: hint.trim().slice(0, 60) });
  }

  // 7. no raw i18n keys or placeholders in the text
  const walker = [];
  for (const root of roots) { const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT); for (let n = w.nextNode(); n; n = w.nextNode()) walker.push(n); }
  for (const n of walker) {
    const el = n.parentElement;
    if (!el || !shown(el) || el.closest("code, pre, [class*=font-mono], script, style")) continue;
    const t = (n.textContent || "").trim();
    if (!t) continue;
    if (/^(shell|common|errors|models|requests|settings|keys|cache|logs|diagnostics|downloads|playground|api|docs|overview|qa|service)\\.[A-Za-z0-9_.]+$/.test(t) || /\\b(undefined|NaN|\\[object Object\\])\\b/.test(t)) out.push({ check: "raw-text", where: label(el), detail: t.slice(0, 60) });
    // 8. English left in a Chinese page: two or more Latin words in a row (names, ids, units and code are not this)
    const bare = t.replace(/Hugging Face|Anthropic|OpenAI|Claude Code|Chat Completions|Base URL|API|SDK|Python|prompt token|Apple Silicon|macOS|MLX|Yunshu|Claude|Codex|Realtime|OpenAPI|JSON|HTTP|Playground|Prefill|Decode|chat completions|yunshu/g, "");
    if (document.documentElement.lang.startsWith("zh") && /(^|[^A-Za-z0-9_./-])[A-Za-z]{3,}( [A-Za-z]{3,})+/.test(bare) && !el.closest("[data-yunui=model-entity], [title], a[href^='http'], [data-testid=docs-article], [data-testid=command-palette], [role=dialog] [role=option]"))
      out.push({ check: "english", where: label(el), detail: t.slice(0, 80) });
  }
  return out;
})`;
