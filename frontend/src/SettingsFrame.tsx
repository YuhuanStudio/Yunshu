import type { ReactNode } from "react";
import { SettingsShell } from "@yuhuanowo/yunui/patterns";
import {
  Braces,
  Keyboard,
  KeyRound,
  Link2,
  Network,
  Palette,
  Server,
  SlidersHorizontal,
  Timer,
} from "lucide-react";
import { t, tr, useLocale } from "./i18n/index.ts";
import { SETTINGS_SECTIONS } from "./route";
import { useMinWidth } from "./ui";

const ICONS = {
  connection: Link2,
  appearance: Palette,
  shortcuts: Keyboard,
  models: Timer,
  config: SlidersHorizontal,
  service: Server,
  network: Network,
  keys: KeyRound,
  api: Braces,
} as const;

/** The settings area in YunUI's settings layout: its sections and the pages under Settings in one grouped list.
 * A new one (MCP servers) is another key of a group here and in `route.ts`. */
export default function SettingsFrame({
  page,
  sub,
  navigate,
  children,
}: {
  page: string;
  sub: string | null;
  navigate: (page: string, id?: string | null) => void;
  children: ReactNode;
}) {
  useLocale();
  const keyboard = useMinWidth(640);
  const sections = SETTINGS_SECTIONS as readonly string[];
  const value =
    page === "settings"
      ? sections.includes(sub ?? "")
        ? (sub as string)
        : "connection"
      : page;
  const item = (key: keyof typeof ICONS) => ({
    key,
    icon: ICONS[key],
    // i18n-keys: settings.nav. shell.page.
    label: sections.includes(key)
      ? tr(`settings.nav.${key}`)
      : tr(`shell.page.${key}`),
  });
  return (
    <div className="flex min-h-0 flex-1 flex-col" data-testid="settings-frame">
      <SettingsShell
        // a phone: the list is a picker under the floating bar, and the page below it needs no room for the bar again
        // Below 1280 px two sidebars leave the page 540 px: the list is the shell's own phone picker there (its
        // breakpoint is fixed at 640, report W30).
        className="min-h-0 flex-1 max-xl:flex-col max-xl:pt-(--bar-clear) max-xl:[&>aside]:hidden max-xl:[&>div>div:first-child]:block"
        sidebarClassName="pt-(--bar-clear) pb-(--island-clear)"
        contentClassName="flex flex-col max-xl:[&>*]:pt-2!"
        header={
          <p className="text-sm font-semibold">{t("shell.page.settings")}</p>
        }
        navigationLabel={t("shell.nav.tabs")}
        value={value}
        onValueChange={(key) =>
          sections.includes(key) ? navigate("settings", key) : navigate(key)
        }
        groups={[
          {
            key: "console",
            label: t("settings.nav.group.console"),
            items: [
              item("connection"),
              item("appearance"),
              // the shortcuts list is for a keyboard: not offered on a phone
              ...(keyboard ? [item("shortcuts")] : []),
            ],
          },
          {
            key: "engine",
            label: t("settings.nav.group.engine"),
            items: [
              item("models"),
              item("config"),
              item("service"),
              item("network"),
            ],
          },
          {
            key: "access",
            label: t("settings.nav.group.access"),
            items: [item("keys"), item("api")],
          },
        ]}
      >
        {children}
      </SettingsShell>
    </div>
  );
}
