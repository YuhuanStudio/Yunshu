import { HOME } from "./route.ts";
import { Fragment, useState, type ReactNode } from "react";
import {
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbLink,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
  Button,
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
  Menu,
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
    <div className="flex h-full min-h-0 flex-col px-2">
      <div
        className="flex shrink-0 flex-col gap-0.5 pb-2"
        data-testid="shell-places"
        // NavItem gives a link no onClick: the press is heard here
        onClick={(e) => {
          const row = (e.target as Element).closest("a");
          if (row?.getAttribute("href") === "#/playground") setInProject(false);
        }}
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
            onClick={onNavigate}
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
        className="yunui-rail-full min-h-0 flex-1 overflow-y-auto pb-2"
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
  // Settings opens over the page: something to press, not a place to be in, so it is a button and has no line.
  const row =
    "w-full justify-start gap-2.5 rounded-xl px-[calc(var(--row-x)-1px)] text-ui text-foreground";
  return (
    <div className="-mx-1 -mb-3 flex flex-col gap-0.5 border-t border-hairline py-2">
      <NavItem
        href="/overview"
        icon={<Gauge size={16} className="shrink-0" />}
        label={t("shell.nav.engine")}
        active={at === "overview" && !listed}
        onClick={onNavigate}
        chevron={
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
        }
      />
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
        <span className="yunui-rail-full min-w-0 flex-1 truncate text-left">
          {t("shell.page.settings")}
        </span>
        <Kbd className="yunui-rail-full max-lg:hidden">⌘,</Kbd>
      </Button>
    </div>
  );
}

/** The top bar, as YunUI draws it: capsules on the window. Where you are and what the engine does at the left, the tools at the right. */
export function ShellBar({
  title,
  collapsed,
  unread,
  onMenu,
  status,
  actions,
  children,
}: {
  title: ReactNode;
  collapsed: boolean;
  unread: boolean;
  onMenu: () => void;
  /** What the engine is doing, beside the breadcrumb. */
  status?: ReactNode;
  /** The page's own controls, before the tools. */
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <header
      className={`shell-bar safe-top-3 safe-x absolute inset-x-0 top-0 lg:right-2 z-30 flex items-center gap-2 transition-[left] duration-(--dur-slow) ease-(--ease-standard) ${collapsed ? "lg:left-[4.25rem]" : "lg:left-64"}`}
      data-testid="shell-bar"
    >
      <span className="relative inline-flex lg:hidden">
        <IconButton
          className="card bar-pill-icon inline-flex items-center justify-center rounded-full"
          icon={<Menu size={18} />}
          label={t("shell.nav.open")}
          onClick={onMenu}
        />
        {unread && (
          <span
            aria-hidden="true"
            data-testid="menu-unread-dot"
            className="pointer-events-none absolute right-1.5 top-1.5 size-2 rounded-full bg-(--error)"
          />
        )}
      </span>
      {title}
      {status}
      <div className="ml-auto flex shrink-0 items-center gap-2">
        {actions}
        {children}
      </div>
    </header>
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
        className="card bar-pill inline-flex shrink-0 items-center whitespace-nowrap rounded-full px-3 text-sm font-semibold"
        data-testid="mobile-title"
      >
        {title}
      </span>
    );
  return (
    <Breadcrumb
      aria-label={t("shell.nav.breadcrumb")}
      className="card bar-pill flex w-fit min-w-0 items-center overflow-hidden whitespace-nowrap rounded-full px-3"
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
