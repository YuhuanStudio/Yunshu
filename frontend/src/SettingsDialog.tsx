import { useEffect, useState, type ReactNode } from "react";
import {
  Dialog,
  DialogContent,
  DialogTitle,
  NavItem,
  SearchInput,
} from "@yuhuanowo/yunui";
import { SettingsShell } from "@yuhuanowo/yunui/patterns";
import {
  AudioLines,
  Blocks,
  Boxes,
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
  ServerCog,
  SlidersHorizontal,
  Sparkles,
  WandSparkles,
} from "lucide-react";
import { SETTINGS_SECTIONS, type Page } from "./route";
import {
  loadStudioMessages,
  loadWorkMessages,
  t,
  tr,
  useLocale,
} from "./i18n/index.ts";
import { TASKS } from "./default-models.ts";
import { InSettings, useMinWidth } from "./ui";

const GROUPS = [
  [
    ["general", SlidersHorizontal],
    ["defaults", Sparkles],
    ["live", AudioLines],
    ["appearance", Palette],
    ["features", Blocks],
    ["shortcuts", Keyboard],
  ],
  [
    ["connectors", Link2],
    ["mcp", Hammer],
    ["skills", WandSparkles],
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

/** The rows of a page the search looks into, beside its name. */
const rowsOf = (key: string): string[] => {
  if (key === "defaults")
    return [
      // i18n-keys: defaults.task.
      ...TASKS.map((task) => tr(`defaults.task.${task}`)),
      t("defaults.voice"),
    ];
  if (key === "live")
    return [
      t("studio.live.role.main"),
      t("studio.live.voice"),
      t("studio.live.turns"),
      t("studio.live.captionsModel"),
      t("studio.live.memory.use"),
      t("studio.live.task.web"),
      t("studio.live.task.draw"),
      t("studio.live.task.model"),
      t("studio.live.task.agent"),
    ];
  return [];
};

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
  const value =
    page === "settings" ? (sub && isSection(sub) ? sub : "general") : page;
  const label = (key: string) =>
    // i18n-keys: settings.nav.
    isSection(key) ? tr(`settings.nav.${key}`) : tr(`shell.page.${key}`);
  const q = query.trim().toLowerCase();
  // the two pages' row names come with their own words, asked for when a search begins
  const [worded, setWorded] = useState(false);
  useEffect(() => {
    if (q && !worded)
      void Promise.all([
        loadWorkMessages("defaults"),
        loadStudioMessages(),
      ]).then(() => setWorded(true));
  }, [q, worded]);
  const groups = GROUPS.map((items, i) => ({
    key: `g${i}`,
    label: (i === 2 ? t("shell.nav.engine") : undefined) as ReactNode,
    items: items
      .filter(
        ([key]) =>
          (key !== "shortcuts" || keyboard || value === key) &&
          (!q ||
            [label(key), key, ...(worded ? rowsOf(key) : [])]
              .join("\n")
              .toLowerCase()
              .includes(q)),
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
          // the lane scrolls
          contentClassName="relative overflow-y-auto"
          navigationLabel={t("shell.page.settings")}
          header={
            <div className="flex flex-col gap-3">
              <DialogTitle className="m-0">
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
            <div className="mx-auto w-full max-w-[808px] px-6 py-10 max-sm:px-4 max-sm:py-4">
              {children}
            </div>
          </InSettings.Provider>
        </SettingsShell>
      </DialogContent>
    </Dialog>
  );
}
