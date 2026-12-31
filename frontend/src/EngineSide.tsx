import {
  Activity,
  ArrowLeft,
  Box,
  Database,
  Download,
  Gauge,
  ScrollText,
  ShieldCheck,
  Stethoscope,
} from "lucide-react";
import { NavItem } from "@yuhuanowo/yunui";
import { SidebarSection } from "@yuhuanowo/yunui/patterns";
import { t, tr, useLocale } from "./i18n/index.ts";
import type { Page } from "./route.ts";

const ROWS = [
  ["overview", Gauge],
  ["models", Box],
  ["downloads", Download],
  ["requests", Activity],
  ["diagnostics", Stethoscope],
  ["logs", ScrollText],
  ["qa", ShieldCheck],
  ["cache", Database],
] as const;

/** The engine's pages as the console's own left navigation while one of them is open, as the docs tree is on a docs page. */
export default function EngineSide({
  page,
  back,
  onNavigate,
}: {
  page: Page;
  /** The page you came from. */
  back: string;
  /** After a row was pressed: the drawer of a narrow screen shuts. */
  onNavigate: () => void;
}) {
  useLocale();
  return (
    <div
      data-testid="engine-side"
      className="flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto px-2"
    >
      <NavItem
        href={back}
        icon={<ArrowLeft size={16} className="shrink-0" />}
        label={t("shell.nav.back")}
        onClick={onNavigate}
      />
      <SidebarSection title={t("shell.nav.engine")}>
        {ROWS.map(([id, Icon]) => (
          <NavItem
            key={id}
            href={`/${id}`}
            icon={<Icon size={16} className="shrink-0" />}
            // i18n-keys: shell.engineNav.
            label={
              id === "downloads"
                ? t("shell.page.downloads")
                : tr(`shell.engineNav.${id}`)
            }
            active={page === id}
            onClick={onNavigate}
          />
        ))}
      </SidebarSection>
    </div>
  );
}
