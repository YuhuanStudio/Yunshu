import { useState, type ReactNode } from "react";
import {
  Dialog,
  DialogContent,
  DialogTitle,
  NavItem,
  SearchInput,
} from "@yuhuanowo/yunui";
import { SettingsShell } from "@yuhuanowo/yunui/patterns";
import {
  Blocks,
  Boxes,
  Cloud,
  Code2,
  ExternalLink,
  Hammer,
  Info,
  Keyboard,
  KeyRound,
  Link2,
  ListTree,
  Network,
  Palette,
  Plug,
  Server,
  ServerCog,
  SlidersHorizontal,
  WandSparkles,
} from "lucide-react";
import { SETTINGS_SECTIONS, type Page } from "./route";
import { t, tr, useLocale } from "./i18n/index.ts";
import { InSettings, useMinWidth } from "./ui";
import { SettingsPane } from "./settings/pane";

const GROUPS = [
  [
    ["general", SlidersHorizontal],
    ["appearance", Palette],
    ["features", Blocks],
    ["shortcuts", Keyboard],
  ],
  [
    ["cloud", Cloud],
    ["connectors", Link2],
    ["mcp", Hammer],
    ["skills", WandSparkles],
    ["hosts", Server],
  ],
  [
    ["connection", Plug],
    ["models", Boxes],
    ["config", ListTree],
    ["service", ServerCog],
    ["network", Network],
    ["keys", KeyRound],
    ["api", Code2],
  ],
  [["about", Info]],
] as const;
const isSection = (key: string) =>
  (SETTINGS_SECTIONS as readonly string[]).includes(key);

/** Settings stand over the page you came from; the sections at the left, one at a time at the right. */
export default function SettingsDialog({
  page,
  sub,
  navigate,
  onClose,
  children,
}: {
  page: Page;
  sub: string | null;
  navigate: (page: string, id?: string | null) => void;
  onClose: () => void;
  children: ReactNode;
}) {
  useLocale();
  // the shortcuts list is for a keyboard: not offered on a phone
  const keyboard = useMinWidth(640);
  const [query, setQuery] = useState("");
  const [pane, setPane] = useState<HTMLElement | null>(null);
  const value =
    page === "settings" ? (sub && isSection(sub) ? sub : "general") : page;
  // cloud models is a page of three parts: it takes the whole content area, not the reading column
  const whole = value === "cloud";
  const label = (key: string) =>
    // i18n-keys: settings.nav.
    isSection(key) ? tr(`settings.nav.${key}`) : tr(`shell.page.${key}`);
  const q = query.trim().toLowerCase();
  const groups = GROUPS.map((items, i) => ({
    key: `g${i}`,
    label: (i === 2 ? t("shell.nav.engine") : undefined) as ReactNode,
    items: items
      .filter(
        ([key]) =>
          (key !== "shortcuts" || keyboard || value === key) &&
          (!q || `${label(key)} ${key}`.toLowerCase().includes(q)),
      )
      .map(([key, icon]) => ({ key: key as string, icon, label: label(key) })),
  })).filter((g) => g.items.length);
  if (!groups.length)
    groups.push({ key: "none", label: t("work.settings.none"), items: [] });
  const choose = (key: string) =>
    isSection(key) ? navigate("settings", key) : navigate(key);
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        aria-describedby={undefined}
        className="settings-dialog flex h-[min(60rem,calc(100dvh-4rem))] max-h-none w-[min(80rem,calc(100vw-4rem))] max-w-none flex-col gap-0 overflow-hidden p-0 max-sm:h-dvh max-sm:w-screen max-sm:rounded-none [&>button:last-child]:hidden"
        data-testid="settings-dialog"
      >
        <SettingsShell
          className="min-h-0 flex-1"
          // the lane scrolls, and is what the whole-area page is laid over
          contentClassName="relative overflow-y-auto"
          navigationLabel={t("shell.page.settings")}
          header={
            <div className="flex flex-col gap-3">
              <DialogTitle className="m-0 text-base font-semibold">
                {t("shell.page.settings")}
              </DialogTitle>
              <SearchInput
                size="sm"
                value={query}
                onChange={setQuery}
                placeholder={t("work.settings.search")}
                clearLabel={t("work.settings.clear")}
                onKeyDown={(e) => {
                  if (e.nativeEvent.isComposing) return;
                  // Esc empties the search before it closes the window
                  if (e.key === "Escape" && query) {
                    e.preventDefault();
                    e.stopPropagation();
                    setQuery("");
                  }
                  if (e.key === "Enter" && groups[0]?.items[0])
                    choose(groups[0].items[0].key);
                }}
              />
            </div>
          }
          onClose={onClose}
          closePosition="corner"
          closeLabel={t("settings.admin.dismiss")}
          groups={groups}
          value={value}
          onValueChange={choose}
          footer={
            <NavItem
              href="/docs"
              icon={<ExternalLink size={14} />}
              label={t("shell.page.docs")}
            />
          }
        >
          <InSettings.Provider value="window">
            <SettingsPane.Provider value={pane}>
              {whole && <div ref={setPane} className="absolute inset-0" />}
              <div
                className={
                  whole
                    ? "hidden"
                    : "mx-auto w-full max-w-[808px] px-6 py-10 max-sm:px-4 max-sm:py-4"
                }
              >
                {children}
              </div>
            </SettingsPane.Provider>
          </InSettings.Provider>
        </SettingsShell>
      </DialogContent>
    </Dialog>
  );
}
