import { NavTabs } from "@yuhuanowo/yunui";
import type { Page } from "./route";
import { t, tr, useLocale } from "./i18n/index.ts";

/** Downloads belong to Models here: that page has the button to them. */
const SHOWN = [
  "overview",
  "models",
  "requests",
  "diagnostics",
  "logs",
  "qa",
  "cache",
] as const;

/** One quiet row over the engine's pages: where you are at the left, what the page can do at the right. */
export default function EngineNav({
  page,
  navigate,
  tabs,
  onSlot,
}: {
  page: Page;
  navigate: (page: string) => void;
  /** The sidebar is a drawer here: the pages are listed over the page instead. */
  tabs: boolean;
  onSlot: (el: HTMLElement | null) => void;
}) {
  useLocale();
  if (!tabs)
    return (
      <div
        ref={onSlot}
        data-testid="page-actions"
        className="mb-4 flex flex-wrap items-center justify-end gap-2 empty:hidden"
      />
    );
  return (
    <div
      className="mb-6 flex flex-wrap items-center justify-between gap-3"
      data-testid="page-tabs"
    >
      <div className="max-w-full overflow-x-auto [scrollbar-width:none]">
        <NavTabs
          ariaLabel={t("shell.nav.tabs")}
          activeKey={page === "downloads" ? "models" : page}
          onChange={navigate}
          tabs={SHOWN.map((id) => ({
            key: id as string,
            // i18n-keys: shell.engineNav.
            label: tr(`shell.engineNav.${id}`),
          }))}
        />
      </div>
      <div ref={onSlot} className="flex flex-wrap items-center gap-2" />
    </div>
  );
}
