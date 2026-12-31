import { HOME } from "./route.ts";
import { Fragment, useState, type ReactNode } from "react";
import {
  Button,
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbLink,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
  IconButton,
  Kbd,
  NavItem,
  StatusIndicator,
} from "@yuhuanowo/yunui";
import {
  BookOpen,
  Bot,
  Folder,
  Gauge,
  MessagesSquare,
  NotebookText,
  Settings,
  Sparkles,
  SquarePen,
  Users,
} from "lucide-react";
import type { EngineStatus } from "./api";
import type { Crumb } from "./breadcrumb";
import { liveDot, livePill } from "./engineView";
import type { OutageView } from "./outage-view";
import type { EngineConnectionPhase } from "./useEngine";
import { topPage, type Page } from "./route";
import { t, tr } from "./i18n/index.ts";

const PLACES = [
  ["playground", MessagesSquare],
  ["studio", Sparkles],
  ["projects", Folder],
  ["agent", Bot],
  ["groups", Users],
  ["notes", NotebookText],
] as const;

/** The sidebar's places, and the conversations under them. */
export function ShellNav({
  page,
  wide,
  hidden,
  onNavigate,
  children,
}: {
  page: Page;
  wide: boolean;
  hidden: readonly string[];
  onNavigate: () => void;
  /** The list under the places: what belongs to the one you are in. */
  children: (place: Page, onProject: (open: boolean) => void) => ReactNode;
}) {
  // A project's conversation is open (the list says so): you are in the project, until you ask for the conversations.
  const [inProject, setInProject] = useState(false);
  const top = topPage(page);
  const at: Page = top === "playground" && inProject ? "projects" : top;
  return (
    // in the drawer of a narrow screen the places and the list scroll as one: on a phone the list alone had no room left
    <div className="flex h-full min-h-0 flex-col px-2 max-lg:overflow-y-auto">
      <div
        className="flex shrink-0 flex-col gap-0.5 pb-2"
        data-testid="shell-places"
      >
        <NavItem
          href="/playground?action=new"
          icon={<SquarePen size={16} className="shrink-0" />}
          label={t("shell.nav.newChat")}
          onClick={onNavigate}
          chevron={<Kbd className="max-lg:hidden">⌥N</Kbd>}
        />
        {PLACES.filter(([id]) => !hidden.includes(id)).map(([id, Icon]) => (
          <NavItem
            key={id}
            href={`/${id}`}
            icon={<Icon size={16} className="shrink-0" />}
            // i18n-keys: shell.page.
            label={tr(`shell.page.${id}`)}
            active={at === id}
            onClick={() => {
              if (id === "playground") setInProject(false);
              onNavigate();
            }}
          />
        ))}
        {/* wide screens have the docs in the title bar */}
        {!wide && (
          <NavItem
            href="/docs"
            icon={<BookOpen size={16} className="shrink-0" />}
            label={t("shell.page.docs")}
            onClick={onNavigate}
          />
        )}
      </div>
      <div
        className="yunui-rail-full min-h-0 flex-1 overflow-y-auto pb-2 max-lg:flex-none max-lg:overflow-visible"
        data-testid="shell-chats"
      >
        {children(at, setInProject)}
      </div>
    </div>
  );
}

/** The engine in one line (all its pages are behind it), and the settings. */
export function ShellFoot({
  page,
  phase,
  status,
  outage,
  rail = false,
  listed = false,
  onNavigate,
}: {
  page: Page;
  phase: EngineConnectionPhase;
  status: EngineStatus | null;
  outage: OutageView["kind"];
  /** The sidebar is narrowed to its icons. */
  rail?: boolean;
  /** The engine's pages are listed above: the one you are on is marked there, not here too. */
  listed?: boolean;
  onNavigate: () => void;
}) {
  const at = topPage(page);
  const pill = livePill(phase, status, outage);
  const online = phase === "online";
  const empty = online && !status?.models.length;
  const said = empty
    ? t("shell.nav.engineEmpty")
    : online && !status?.serving_paused
      ? t("shell.nav.engineOk")
      : pill.phase;
  if (rail)
    return (
      <div className="flex flex-col items-center gap-1 pb-2">
        <span className="relative inline-flex">
          <IconButton
            icon={<Gauge size={16} />}
            label={`${t("shell.nav.engine")} · ${said}`}
            pressed={at === "overview" && !listed}
            onClick={() => {
              location.hash = "#/overview";
            }}
          />
          <StatusIndicator
            className="absolute right-1 top-1"
            status={empty ? "away" : online ? "online" : liveDot(pill.tone)}
          />
        </span>
        <IconButton
          icon={<Settings size={16} />}
          label={t("shell.page.settings")}
          aria-haspopup="dialog"
          onClick={() => {
            location.hash = "#/settings";
          }}
        />
      </div>
    );
  // the engine and the settings are something to press, not a place in the list above: buttons, without its line
  const row =
    "w-full justify-start gap-2.5 rounded-xl px-[calc(var(--row-x)-1px)] text-ui text-foreground";
  return (
    <div className="-mx-1 -mb-3 flex flex-col gap-0.5 border-t border-hairline py-2">
      <Button variant="ghost" className={row} asChild>
        <a
          href="#/overview"
          aria-current={at === "overview" && !listed ? "page" : undefined}
          onClick={onNavigate}
        >
          <Gauge size={16} className="text-(--text-tertiary)" />
          <span className="min-w-0 flex-1 truncate text-left">
            {t("shell.nav.engine")}
          </span>
          <span
            className="flex items-center gap-1.5 text-xs font-normal text-muted-foreground"
            data-testid="shell-engine"
            data-phase={phase}
          >
            <StatusIndicator
              status={empty ? "away" : online ? "online" : liveDot(pill.tone)}
            />
            {said}
          </span>
        </a>
      </Button>
      <Button
        variant="ghost"
        className={row}
        aria-haspopup="dialog"
        aria-expanded={at === "settings"}
        onClick={() => {
          location.hash = "#/settings";
          onNavigate();
        }}
      >
        <Settings size={16} className="text-(--text-tertiary)" />
        <span className="min-w-0 flex-1 truncate text-left">
          {t("shell.page.settings")}
        </span>
        <Kbd className="max-lg:hidden">⌘,</Kbd>
      </Button>
    </div>
  );
}

/** Where the page is. A page at the top level is its name alone. */
export function Crumbs({
  crumbs,
  title,
  wide,
}: {
  crumbs: Crumb[];
  title: string;
  wide: boolean;
}) {
  if (!wide)
    return (
      <span
        className="truncate text-sm font-semibold"
        data-testid="mobile-title"
      >
        {title}
      </span>
    );
  return (
    <Breadcrumb
      aria-label={t("shell.nav.breadcrumb")}
      className="flex min-w-0 items-center overflow-hidden"
    >
      <BreadcrumbList className="flex-nowrap gap-2 overflow-hidden sm:gap-2">
        <BreadcrumbItem className="shrink-0">
          <BreadcrumbLink href={`#/${HOME}`}>
            {t("shell.brand.name")}
          </BreadcrumbLink>
        </BreadcrumbItem>
        {crumbs.map((c, i) => (
          <Fragment key={`${i}:${c.label}`}>
            <BreadcrumbSeparator />
            <BreadcrumbItem className="min-w-0">
              {c.href ? (
                <BreadcrumbLink href={c.href}>{c.label}</BreadcrumbLink>
              ) : (
                <BreadcrumbPage className="truncate">{c.label}</BreadcrumbPage>
              )}
            </BreadcrumbItem>
          </Fragment>
        ))}
      </BreadcrumbList>
    </Breadcrumb>
  );
}
