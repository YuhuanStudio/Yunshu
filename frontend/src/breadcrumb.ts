import { SETTINGS_SECTIONS, PARENT, type Page } from "./route.ts";
import { t, tr } from "./i18n/index.ts";

export type Crumb = { label: string; href?: string };

/**
 * The shell breadcrumb for a route: every ancestor is a link, the last crumb is the page you are on, and it
 * is always a display name, never the raw route id (a settings section, a model id, a doc path).
 * `#/settings/config` -> Yunshu > Settings > Effective settings; `#/downloads` -> Yunshu > Models > Downloads.
 */
export function breadcrumbTrail(
  page: Page,
  sub: string | null,
  names: { doc: string | null; model: (id: string) => string },
): Crumb[] {
  const title = (p: string) => tr(`shell.page.${p}`);
  if (page === "docs")
    return sub
      ? [{ label: title("docs"), href: "#/docs" }, { label: names.doc ?? "…" }]
      : [{ label: title("docs") }];
  if (page === "models" && sub)
    return [
      { label: title("models"), href: "#/models" },
      { label: names.model(sub) },
    ];
  if (
    page === "settings" &&
    sub &&
    (SETTINGS_SECTIONS as readonly string[]).includes(sub)
  )
    return [
      { label: title("settings"), href: "#/settings" },
      // i18n-keys: settings.nav.
      { label: t(`settings.nav.${sub}` as never) },
    ];
  const parent = PARENT[page];
  if (parent)
    return [
      {
        label: parent === "overview" ? t("shell.nav.engine") : title(parent),
        href: `#/${parent}`,
      },
      { label: title(page) },
    ];
  return [{ label: title(page) }];
}
