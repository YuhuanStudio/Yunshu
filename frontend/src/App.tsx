import { IconConnection } from "./icon-connection";
import {
  Fragment,
  Suspense,
  useSyncExternalStore,
  useEffect,
  useRef,
  useState,
  type AnchorHTMLAttributes,
} from "react";
import { BRAND_MARK_SRC } from "./BrandMark";
import { lazyPage, warmPages, lazyPart } from "./lazy-page";
import { breadcrumbTrail } from "./breadcrumb";
import {
  Breadcrumb,
  BreadcrumbItem,
  BreadcrumbLink,
  BreadcrumbList,
  BreadcrumbPage,
  BreadcrumbSeparator,
  Button,
  CommandPalette,
  IconButton,
  Kbd,
  Spinner,
  Toaster,
  useCommandPaletteShortcut,
  type CommandPaletteItem,
  ScrollFade,
  ThemeToggle,
  NavTabs,
  ConfirmHost,
} from "@yuhuanowo/yunui";
import { AlertLayer } from "./AlertLayer.tsx";
import { Sidebar } from "@yuhuanowo/yunui/patterns";
import { YunUIProvider } from "@yuhuanowo/yunui/adapters";
import {
  Activity,
  Box,
  Code2,
  Database,
  Download,
  Gauge,
  Keyboard,
  KeyRound,
  Languages,
  Menu,
  MessageSquare,
  Moon,
  Pause,
  Play,
  ScrollText,
  Search,
  Sparkles,
  PanelLeftOpen,
  Settings as SettingsIcon,
  Stethoscope,
  Sun,
  BookOpen,
  Bot,
} from "lucide-react";
import { useEngine } from "./useEngine";
import { LivePill } from "./LivePill";
import { tabTitle } from "./engineView";
import { kindLabel } from "./model-activity";
import type { Connection } from "./api";
import { FooterStatus } from "./FooterStatus";

import { docHref } from "./docs/links.ts";
import { useDocTitle } from "./docs/title-store.ts";
import type { SearchHit } from "./docs/types.ts";
import { PageBoundary } from "./PageBoundary";
import { LanguageSwitch } from "./LanguageSwitch";
import {
  LOCALES,
  loadSettingsMessages,
  loadStudioMessages,
  loadAgentMessages,
  loadPlaygroundMessages,
  loadLogsMessages,
  loadQaMessages,
  LOCALE_NAMES,
  has,
  loadPartMessages,
  setLocale,
  t,
  tr,
  useLocale,
} from "./i18n/index.ts";
import {
  elapsed,
  modelLabel,
  sizeGb,
  staleText,
  useMinWidth,
  useNow,
} from "./ui";
import { NotificationCenter } from "./NotificationCenter";
import { SignalsProvider, useShellSignals } from "./signals";
import { rememberedToken, rememberIfApplied } from "./token-store";
import {
  CHORDS,
  PAGES,
  SETTINGS_SECTIONS,
  TABS,
  topPage,
  VERBS,
  isTypingTarget,
  parseRoute,
  routeHref,
  type Page,
} from "./route";
const AskAI = lazyPart(async () => {
  const [module] = await Promise.all([
    import("./docs/AskAI"),
    loadPlaygroundMessages(),
  ]);
  return module;
});
const DocsNav = lazyPart(() => import("./docs/DocsNav"));
const ShortcutsSheet = lazyPage(() =>
  import("./Shortcuts").then((m) => ({ default: m.ShortcutsSheet })),
);
// The sidebar rail draws model icons and names from the YunUI AI entry (the icon library, ~20 KB gzip); loading it
// after first paint keeps it out of the shared entry. It sits at the sidebar's bottom edge, so its arrival moves nothing.
const ModelRail = lazyPart(() =>
  import("./ModelRail").then((m) => ({ default: m.ModelRail })),
);

const Dashboard = lazyPage(() =>
  import("./Dashboard").then((m) => ({ default: m.Dashboard })),
);
// its sentences load with it, out of the entry chunk
const AdminKeyDialog = lazyPart(async () => {
  const [dialog] = await Promise.all([
    import("./AdminKeyDialog"),
    loadPartMessages(),
  ]);
  return dialog;
});
/** The dialog's code is fetched when a change is first refused. */
function AdminKeyPrompt() {
  const request = useSyncExternalStore(subscribeKeyRequest, pendingKeyRequest);
  return request ? (
    <Suspense fallback={null}>
      <AdminKeyDialog />
    </Suspense>
  ) : null;
}
const Models = lazyPage(() =>
  import("./Models").then((m) => ({ default: m.Models })),
);
const Requests = lazyPage(() =>
  import("./Requests").then((m) => ({ default: m.Requests })),
);
const Settings = lazyPage(async () => {
  const [module] = await Promise.all([
    import("./Settings"),
    loadSettingsMessages(),
  ]);
  return { default: module.Settings };
});
const ApiView = lazyPage(() =>
  import("./ApiAccess").then((m) => ({ default: m.ApiView })),
);
import {
  pendingKeyRequest,
  signOutAdminKeys,
  subscribeKeyRequest,
} from "./admin-key.ts";
import { operationResult } from "./operation-result";
const Diagnostics = lazyPage(() =>
  import("./Diagnostics").then((m) => ({ default: m.Diagnostics })),
);
const Playground = lazyPage(async () => {
  const [module] = await Promise.all([
    import("./Playground"),
    loadPlaygroundMessages(),
  ]);
  return { default: module.Playground };
});
const Agent = lazyPage(async () => {
  const [module] = await Promise.all([
    import("./Agent"),
    loadAgentMessages(),
    loadPlaygroundMessages(),
  ]);
  return { default: module.Agent };
});
const Studio = lazyPage(async () => {
  const [module] = await Promise.all([
    import("./Studio"),
    loadStudioMessages(),
  ]);
  return { default: module.Studio };
});
const Downloads = lazyPage(() => import("./Downloads"));
const Cache = lazyPage(() => import("./Cache"));
const Keys = lazyPage(() => import("./Keys"));
const Docs = lazyPage(() => import("./Docs"));
const Logs = lazyPage(async () => {
  const [module] = await Promise.all([import("./Logs"), loadLogsMessages()]);
  return { default: module.default };
});
const Qa = lazyPage(async () => {
  const [module] = await Promise.all([import("./Qa"), loadQaMessages()]);
  return { default: module.default };
});
// A deep link (`#/requests`) starts its page chunk now, while the language and the shell are still loading, so the
// page area is not an empty box for the length of a chunk fetch after the shell paints.
({
  overview: Dashboard,
  models: Models,
  requests: Requests,
  settings: Settings,
  api: ApiView,
  diagnostics: Diagnostics,
  playground: Playground,
  studio: Studio,
  agent: Agent,
  downloads: Downloads,
  cache: Cache,
  keys: Keys,
  docs: Docs,
  logs: Logs,
  qa: Qa,
})[parseRoute(location.hash).page as string]?.preload();
// i18n-keys: shell.page.
const pageTitle = (page: string) => tr(`shell.page.${page}`);
/** Outgoing page fade before a route change (ms). The incoming page does the soft entrance itself. */
const PAGE_OUT_MS = 100;
const route = () => {
  const { page, sub } = parseRoute(location.hash);
  return { page, sub };
};
function stored(key: string, fallback: string) {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}
function base() {
  const value = stored("yunshu.console.url", location.origin);
  try {
    const u = new URL(value);
    if (
      ["http:", "https:"].includes(u.protocol) &&
      !u.username &&
      !u.password &&
      !u.search &&
      !u.hash
    )
      return value;
  } catch {}
  return location.origin;
}
/** YunUI asks for `<namespace>.<key>`; its own strings live in the `yunui` dictionary. */
const translators = new Map<string, ReturnType<typeof makeTranslator>>();
function makeTranslator(namespace: string | undefined) {
  return (key: string, values?: Record<string, unknown>) => {
    const full = `yunui.${namespace ? namespace + "." : ""}${key}`;
    // Unknown keys come back as the key itself: YunUI then uses its own English fallback.
    return has(full)
      ? // i18n-keys: yunui.
        tr(full, values as Record<string, string | number>)
      : key;
  };
}
// One stable function per namespace and locale: YunUI puts the translator in effect deps.
const adapters = {
  // Routes are hash routes: a root-relative href ("/overview", the sidebar's home link) is a hash link.
  Link: ({ href, ...rest }: AnchorHTMLAttributes<HTMLAnchorElement>) => (
    <a
      href={href?.startsWith("/") && !href.startsWith("//") ? `#${href}` : href}
      {...rest}
    />
  ),
  useT: (namespace?: string) => {
    const locale = useLocale();
    const id = `${locale}:${namespace ?? ""}`;
    let fn = translators.get(id);
    if (!fn) {
      fn = makeTranslator(namespace);
      translators.set(id, fn);
    }
    return fn;
  },
};
/** The scrolling area of a page. */
const PAGE_SCROLL =
  "relative mb-(--alert-reserve,0px) min-h-0 flex-1 overflow-y-scroll scroll-pt-(--bar-clear) p-4 pb-[calc(var(--island-clear)+1rem)] pt-[calc(var(--bar-clear)+1rem)] [scrollbar-gutter:stable] lg:p-6 lg:pb-[calc(var(--island-clear)+1rem)] lg:pt-[calc(var(--bar-clear)+1.5rem)]";

/**
 * A new page starts at its top. The scroller outlives the route (React keeps it, hidden, while a lazy
 * page loads, and the browser then restores its old offset), so the reset happens when the new page's own
 * container mounts, once the scroller is shown again.
 */
function startAtTop(el: HTMLElement | null) {
  const scroller = el?.parentElement;
  if (!scroller) return;
  scroller.scrollTop = 0;
  // The second reset (next frame) exists for the browser's offset restore; it must not undo a person who has already started
  // scrolling in that frame (a trackpad flick as the page appears, more likely on a loaded host).
  let touched = false;
  const touch = () => {
    touched = true;
  };
  const targets: [EventTarget, string][] = [
    [scroller, "wheel"],
    [scroller, "touchstart"],
    [scroller, "pointerdown"],
    [document, "keydown"],
  ];
  for (const [target, type] of targets)
    target.addEventListener(type, touch, { passive: true });
  requestAnimationFrame(() => {
    for (const [target, type] of targets)
      target.removeEventListener(type, touch);
    if (!touched) scroller.scrollTop = 0;
  });
}

/** Pages that need the engine to be useful: offline they say so and show the last data they have. */
const ENGINE_PAGES = new Set<string>([
  "overview",
  "requests",
  "models",
  "downloads",
  "cache",
  "diagnostics",
  "logs",
  "qa",
  "keys",
  "playground",
  "studio",
  "agent",
]);
/** The pages that are only numbers from the engine: dimmed while those numbers are stale (the overview dims itself). */
const DIM_PAGES = new Set<string>([
  "requests",
  "models",
  "cache",
  "diagnostics",
  "downloads",
]);

/** The tab strip of a page that has tabs (models, diagnostics, settings and the pages that live in them). */
function PageTabs({
  page,
  sub,
  navigate,
}: {
  page: Page;
  sub: string | null;
  navigate: (page: string, id?: string | null) => void;
}) {
  useLocale();
  const keyboard = useMinWidth(640);
  const tabs = TABS[topPage(page)];
  if (!tabs) return null;
  if (topPage(page) === "settings") {
    // One strip: the settings sections, then the pages that live under Settings.
    const section = (SETTINGS_SECTIONS as readonly string[]).includes(sub ?? "")
      ? (sub as string)
      : "connection";
    return (
      <div className="mb-4" data-testid="page-tabs">
        <NavTabs
          ariaLabel={t("shell.nav.tabs")}
          activeKey={page === "settings" ? section : page}
          onChange={(key) =>
            (SETTINGS_SECTIONS as readonly string[]).includes(key)
              ? navigate("settings", key)
              : navigate(key)
          }
          tabs={[
            ...SETTINGS_SECTIONS.filter(
              // the shortcuts list is for a keyboard: not offered on a phone
              (key) => key !== "shortcuts" || keyboard,
            ).map((key) => ({
              key: key as string,
              label: t(`settings.nav.${key}`),
            })),
            ...tabs
              .filter((id) => id !== "settings")
              .map((id) => ({
                key: id as string,
                // i18n-keys: shell.page.
                label: tr(`shell.page.${id}`),
              })),
          ]}
        />
      </div>
    );
  }
  return (
    <div className="mb-4" data-testid="page-tabs">
      <NavTabs
        ariaLabel={t("shell.nav.tabs")}
        activeKey={page}
        onChange={navigate}
        tabs={tabs.map((id) => ({
          key: id,
          // i18n-keys: shell.page.
          label: tr(`shell.page.${id}`),
        }))}
      />
    </div>
  );
}

import { useTheme } from "next-themes";
import { installThemeTransition, THEME_COLOR } from "./theme-transition";
import { setCalm } from "./calm-state.ts";
import { isCalm } from "./outage-view.ts";

export default function App() {
  const { resolvedTheme, setTheme } = useTheme();
  const dark = resolvedTheme !== "light";
  /** The palette's one-step switch: light <-> the zinc dark. Choosing among all four lives in the ThemeToggle. */
  const toggleTheme = () => setTheme(dark ? "light" : "dark");
  const locale = useLocale();
  const docTitle = useDocTitle();
  const [{ page, sub }, setRoute] = useState(route),
    [menu, setMenu] = useState(false),
    [collapsed, setCollapsed] = useState(() => {
      try {
        return localStorage.getItem("yunshu.console.sidebar") === "collapsed";
      } catch {
        return false;
      }
    }),
    [connection, setConnection] = useState<Connection>(() => ({
      baseUrl: base(),
      // Opt-in: only a token the user chose to remember on this device.
      token: rememberedToken(base()),
    })),
    [revision, setRevision] = useState(0),
    [busy, setBusy] = useState<string | null>(null),
    [notice, setNotice] = useState<{ error: boolean; text: string } | null>(
      null,
    ),
    [testModel, setTestModel] = useState("");
  // Once opened, the Playground stays mounted: leaving it must not abort the answer or drop the chat.
  const [playgroundSeen, setPlaygroundSeen] = useState(false);
  // The Studio too: a generation or a video job goes on while another page is read.
  const [studioSeen, setStudioSeen] = useState(false);
  const studioSub = useRef<string | null>(null);
  const engine = useEngine(connection);
  // Errors raised while the engine is away on purpose (a measurement pause, a restart) say so calmly.
  const outageKind = engine.outage.kind;
  setCalm(
    engine.phase === "online" || !isCalm(outageKind)
      ? null
      : outageKind === "paused"
        ? "paused"
        : "waiting",
  );
  const staleNow = useNow(engine.phase === "offline");
  const signals = useShellSignals(engine, connection);
  // Phones (< 640px): the top bar is the hamburger and the title only; search and the bell
  // live in the menu sheet, and the hamburger carries a dot while something is unread.
  const wide = useMinWidth(640);
  const [askOpen, setAskOpen] = useState(false);
  const [askSeed, setAskSeed] = useState("");
  const [askMounted, setAskMounted] = useState(false);
  const openAsk = () => {
    setAskSeed(query === t("docs.ask.title") ? "" : query);
    setAskMounted(true);
    setAskOpen(true);
  };
  useEffect(() => {
    const open = () => {
      setAskSeed("");
      setAskMounted(true);
      setAskOpen(true);
    };
    addEventListener("yunshu-docs-ask", open);
    return () => removeEventListener("yunshu-docs-ask", open);
  }, []);
  const [help, setHelp] = useState(false);
  // The shortcuts sheet opens on `?` only: its chunk stays out of the entry and warms at idle (lazyPage);
  // once opened it stays mounted so the close animation runs.
  const [helpSeen, setHelpSeen] = useState(false);
  const openHelp = () => {
    setHelpSeen(true);
    setHelp(true);
  };
  const loadedModels = engine.status?.models.filter((m) => m.loaded) ?? [];
  const [palette, setPalette] = useState(false),
    [query, setQuery] = useState("");
  // The floating bar sits over the page, not inside its scroller, so its right inset must stop at the scroller's
  // content edge (the classic scrollbar is inside the scroller); otherwise the theme toggle sits a bar-width off.
  const [pageScroller, setPageScroller] = useState<HTMLElement | null>(null);
  const [scrollbarW, setScrollbarW] = useState(0);
  useEffect(() => {
    if (!pageScroller) return;
    const measure = () =>
      setScrollbarW(pageScroller.offsetWidth - pageScroller.clientWidth);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(pageScroller);
    return () => ro.disconnect();
  }, [pageScroller]);
  // Focus goes back to whatever opened the palette (button or shortcut).
  const paletteOpener = useRef<HTMLElement | null>(null);
  const paletteFocusTimer = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );
  const openPalette = () => {
    clearTimeout(paletteFocusTimer.current);
    paletteOpener.current =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    setPalette(true);
  };
  const closePalette = () => {
    setPalette(false);
    setQuery("");
    const opener = paletteOpener.current;
    paletteOpener.current = null;
    paletteFocusTimer.current = setTimeout(() => {
      if (opener?.isConnected) opener.focus();
      else document.getElementById("main-content")?.focus();
    }, 0);
  };
  useCommandPaletteShortcut(openPalette);
  const skipToMain = (event: { preventDefault: () => void }) => {
    event.preventDefault();
    document.getElementById("main-content")?.focus();
  };
  useEffect(() => {
    try {
      localStorage.setItem(
        "yunshu.console.sidebar",
        collapsed ? "collapsed" : "open",
      );
    } catch {
      /* storage may be unavailable */
    }
  }, [collapsed]);
  // The tab title carries the live phase: written at most once a second (the status polls at 4 Hz,
  // and a tab strip that rewrites its text four times a second flickers), at once on a page,
  // phase or language change.
  const titleAt = useRef({ at: 0, key: "" });
  useEffect(() => {
    const write = () => {
      titleAt.current.at = Date.now();
      document.title =
        engine.phase === "offline"
          ? t("shell.engine.tab.offline", {
              page: pageTitle(page),
              brand: t("shell.brand.name"),
            })
          : tabTitle(engine.status, pageTitle(page));
    };
    const key = `${engine.phase}|${page}|${locale}`;
    const wait = 1000 - (Date.now() - titleAt.current.at);
    if (key !== titleAt.current.key || wait <= 0) {
      titleAt.current.key = key;
      write();
      return;
    }
    const id = setTimeout(write, wait);
    return () => clearTimeout(id);
  }, [engine.status, engine.phase, page, locale]);
  // After a navigation, focus moves to the page heading so Tab continues into
  // the content instead of restarting from the top of the document.
  const lastRoute = useRef(`${page}/${sub}`);
  useEffect(() => {
    // Compared by value, not "first run", so React StrictMode's second effect pass cannot steal focus.
    if (lastRoute.current === `${page}/${sub}`) return;
    lastRoute.current = `${page}/${sub}`;
    // The new page may still be loading (a lazy chunk): wait until the same
    // heading is seen twice in a row with no loading placeholder, then focus it.
    let tries = 0;
    let seen: Element | null = null;
    let timer: ReturnType<typeof setTimeout>;
    const find = () => {
      const h1 = document.querySelector<HTMLElement>("#main-content h1");
      const loading = document.querySelector('[data-testid="page-loading"]');
      // A lazy page must not take focus back after the reader starts interacting.
      if (
        document.activeElement?.closest(
          "input, textarea, select, button, [role=dialog]",
        )
      )
        return;
      if (h1 && !loading && h1 === seen) {
        h1.setAttribute("tabindex", "-1");
        h1.focus({ preventScroll: true });
        return;
      }
      seen = loading ? null : h1;
      if (++tries < 60) timer = setTimeout(find, 50);
    };
    timer = setTimeout(find, 50);
    return () => clearTimeout(timer);
  }, [page, sub]);
  // `?` opens the shortcuts sheet; `g` then a letter goes to a page.
  useEffect(() => {
    let chord = 0;
    const onKey = (e: KeyboardEvent) => {
      if (
        e.metaKey ||
        e.ctrlKey ||
        e.altKey ||
        isTypingTarget(e.target as HTMLElement | null)
      )
        return;
      if (e.key === "?") {
        e.preventDefault();
        openHelp();
        return;
      }
      if (chord && Date.now() - chord < 1200) {
        const target = CHORDS[e.key.toLowerCase()];
        chord = 0;
        if (target) {
          e.preventDefault();
          go(routeHref(target));
        }
        return;
      }
      chord = e.key === "g" ? Date.now() : 0;
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, []);
  const commands: CommandPaletteItem[] = [
    {
      id: "docs-ask",
      title: t("docs.ask.title"),
      description: t("docs.ask.subtitle"),
      group: t("shell.cmd.docs"),
      onSelect: openAsk,
    },
    ...PAGES.map((key) => ({
      id: "go:" + key,
      title: pageTitle(key),
      group: t("shell.cmd.go"),
      onSelect: () => navigate(key),
    })),
    ...VERBS.map((v) => ({
      id: "verb:" + v.id,
      // i18n-keys: shell.cmd.verb.
      title: tr(`shell.cmd.verb.${v.id}`),
      group: t("shell.cmd.verbs"),
      onSelect: () => go(v.href),
    })),
    ...(engine.status?.models ?? []).map((m) => ({
      id: "model:" + m.id,
      title: modelLabel(m.id),
      description: `${kindLabel(m.kind)} · ${sizeGb(m.size_gb)} · ${m.loaded ? t("shell.cmd.loaded") : t("shell.cmd.notLoaded")}`,
      group: t("shell.cmd.models"),
      onSelect: () =>
        go(
          routeHref("models", {
            action: m.loaded ? "unload" : "load",
            model: m.id,
          }),
        ),
    })),
    ...LOCALES.filter((l) => l !== locale).map((l) => ({
      id: "lang:" + l,
      title: t("shell.cmd.language", { name: LOCALE_NAMES[l] }),
      icon: <Languages size={14} />,
      group: t("shell.cmd.actions"),
      onSelect: () => void setLocale(l),
    })),
    {
      id: "help",
      title: t("shell.cmd.shortcuts"),
      icon: <Keyboard size={14} />,
      group: t("shell.cmd.actions"),
      onSelect: () => openHelp(),
    },
    {
      id: "polling",
      title: engine.polling ? t("shell.cmd.pause") : t("shell.cmd.resume"),
      icon: engine.polling ? <Pause size={14} /> : <Play size={14} />,
      group: t("shell.cmd.actions"),
      onSelect: () => engine.setPolling(!engine.polling),
    },
    {
      id: "theme",
      title: dark ? t("shell.top.themeLight") : t("shell.top.themeDark"),
      icon: dark ? <Sun size={14} /> : <Moon size={14} />,
      group: t("shell.cmd.actions"),
      onSelect: () => toggleTheme(),
    },
  ];
  const q = query.trim().toLowerCase();
  // Docs search: the per-locale text index loads on the first query typed in the palette.
  const [docHits, setDocHits] = useState<SearchHit[]>([]);
  useEffect(() => {
    if (!palette || q.length < 2) {
      setDocHits([]);
      return;
    }
    let live = true;
    import("./docs/data.ts")
      .then(async (m) => {
        const [index, { queryDocs }] = await Promise.all([
          m.loadSearch(locale),
          import("./docs/orama"),
        ]);
        return queryDocs(index, q);
      })
      .then(
        (hits) => live && setDocHits(hits),
        () => live && setDocHits([]),
      );
    return () => {
      live = false;
    };
  }, [palette, q, locale]);
  const docItems: CommandPaletteItem[] = docHits.map((h) => ({
    id: "doc:" + h.slug + (h.heading ? "#" + h.heading.id : ""),
    title: h.heading ? `${h.title} › ${h.heading.text}` : h.title,
    description: h.snippet,
    icon: <BookOpen size={14} />,
    group: t("shell.cmd.docs"),
    onSelect: () => go(docHref(h.slug, h.heading?.id)),
  }));
  const listed = [
    ...(q
      ? commands.filter((c) =>
          `${c.title} ${c.description ?? ""} ${c.id}`.toLowerCase().includes(q),
        )
      : commands),
    ...docItems,
    ...(q
      ? [
          {
            id: "docs-ask-question",
            title: t("docs.ask.title"),
            description: t("docs.ask.subtitle"),
            group: t("shell.cmd.docs"),
            onSelect: openAsk,
          },
        ]
      : []),
  ];
  // The palette renders one section per run of the same group, keyed by the group name: Ask AI (a docs command) at
  // the top and the docs hits at the end made two "Docs" sections with one key. Keep each group's items together, in
  // the order the groups first appear.
  const groupOrder = [...new Set(listed.map((c) => c.group))];
  const shown = groupOrder.flatMap((g) => listed.filter((c) => c.group === g));
  // The route as last applied: navigate() sets it before the hashchange it causes, so that echo is ignored.
  useEffect(() => {
    const id = setTimeout(warmPages, 1500);
    return () => clearTimeout(id);
  }, []);
  const crumbs = breadcrumbTrail(page, sub, {
    doc: docTitle,
    model: modelLabel,
  });
  const deep = crumbs.length > 1;
  if (page === "playground" && !playgroundSeen) setPlaygroundSeen(true);
  if (page === "studio") {
    studioSub.current = sub;
    if (!studioSeen) setStudioSeen(true);
  }
  const routeRef = useRef({ page, sub });
  const [leaving, setLeaving] = useState(false);
  const leaveTimer = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );
  const pendingRoute = useRef<(() => void) | null>(null);
  /** Runs the queued route change (once): the outgoing fade has ended, or the safety timer fired. */
  function finishLeave() {
    clearTimeout(leaveTimer.current);
    const apply = pendingRoute.current;
    pendingRoute.current = null;
    if (!apply) return;
    apply();
    setLeaving(false);
  }
  function changePage(apply: () => void) {
    // Without a page wrapper to fade (Playground) or under reduced motion the change is immediate.
    if (
      !document.querySelector("[data-page-wrap]") ||
      matchMedia("(prefers-reduced-motion: reduce)").matches
    ) {
      apply();
      return;
    }
    pendingRoute.current?.();
    pendingRoute.current = apply;
    setLeaving(true);
    // The fade's animationend moves on; this only covers an animation that never runs.
    leaveTimer.current = setTimeout(finishLeave, PAGE_OUT_MS * 3);
  }
  useEffect(() => {
    const fn = () => {
      const next = route();
      const cur = routeRef.current;
      if (next.page === cur.page && next.sub === cur.sub) return;
      routeRef.current = next;
      const apply = () => {
        setRoute(next);
        setMenu(false);
      };
      // Back/forward and links: a new page fades the old one out first.
      if (next.page !== cur.page) changePage(apply);
      else apply();
    };
    fn(); // a hash written between the first render and this effect was not heard
    addEventListener("hashchange", fn);
    return () => removeEventListener("hashchange", fn);
  }, []);
  useEffect(() => {
    // The browser chrome (Safari's toolbar, an installed app's title bar) follows the console's own theme.
    for (const meta of document.querySelectorAll<HTMLMetaElement>(
      'meta[name="theme-color"]',
    ))
      meta.content = THEME_COLOR[resolvedTheme ?? "light"] ?? THEME_COLOR.light;
  }, [resolvedTheme]);
  useEffect(installThemeTransition, []);
  function navigate(p: string, id: string | null = null) {
    location.hash = "/" + p + (id ? "/" + encodeURIComponent(id) : "");
    const from = routeRef.current.page;
    routeRef.current = { page: p as Page, sub: id };
    const apply = () => {
      setRoute({ page: p as Page, sub: id });
      setMenu(false);
      setNotice(null);
    };
    // A page change fades the old page out (100 ms), then the new one does the soft entrance (200 ms).
    if (p !== from) changePage(apply);
    else apply();
  }
  /** Follow a console link (`#/models?action=load`): the hashchange listener routes it. */
  function go(href: string) {
    if (location.hash === href)
      dispatchEvent(new HashChangeEvent("hashchange"));
    else location.hash = href;
    setNotice(null);
  }
  /** The in-place token prompt: keep the page, take the token, optionally remember it. */
  function unlock(token: string, remember: boolean) {
    const applied = save({ baseUrl: connection.baseUrl, token });
    rememberIfApplied(applied, remember, connection.baseUrl, token);
  }
  async function perform(key: string, action: () => Promise<unknown>) {
    if (busy) return;
    setBusy(key);
    setNotice(null);
    try {
      const result = await action();
      await engine.refresh();
      setNotice(operationResult(key, result));
    } catch (e) {
      setNotice({
        error: true,
        text:
          e instanceof Error && /timed out/i.test(e.message)
            ? t("errors.operation.timeout")
            : e instanceof Error
              ? e.message
              : String(e),
      });
    } finally {
      setBusy(null);
    }
  }
  /** False when the change was refused (the engine is busy): nothing was applied. */
  function save(next: Connection): boolean {
    if (busy) return false;
    if (next.baseUrl !== connection.baseUrl || next.token !== connection.token)
      signOutAdminKeys();
    setConnection(next);
    setRevision((v) => v + 1);
    setNotice(null);
    setTestModel("");
    try {
      localStorage.setItem("yunshu.console.url", next.baseUrl);
    } catch {
      setNotice({
        error: false,
        text: t("errors.operation.saveAddressFailed"),
      });
    }
    return true;
  }
  return (
    <IconConnection.Provider value={connection}>
      <YunUIProvider adapters={adapters}>
        <SignalsProvider value={signals}>
          <Toaster position="bottom-center" offset={56} />
          <AdminKeyPrompt />
          <div className="relative h-dvh overflow-hidden bg-(--bg-window)">
            <a href="#main-content" className="skip-link" onClick={skipToMain}>
              {t("shell.nav.skip")}
            </a>
            <Sidebar
              appName="Yunshu"
              logoSrc={BRAND_MARK_SRC}
              className="pt-[env(safe-area-inset-top)]"
              ariaLabel={t("shell.nav.ariaLabel")}
              currentPath={"/" + topPage(page)}
              isOpen={menu}
              onClose={() => setMenu(false)}
              closeLabel={t("shell.nav.collapse")}
              onNavigate={(href) => navigate(href.replace(/^\//, ""))}
              homeHref="/overview"
              collapsed={collapsed}
              onToggleCollapse={() => setCollapsed((v) => !v)}
              loading={engine.phase === "connecting" && !engine.status}
              // On a docs page the console's own nav is the docs tree (the phone drawer too).
              {...(page === "docs"
                ? {
                    children: (
                      <Suspense fallback={null}>
                        <DocsNav
                          slug={sub || "index"}
                          onNavigate={() => setMenu(false)}
                        />
                      </Suspense>
                    ),
                  }
                : {})}
              sections={[
                {
                  title: t("shell.nav.section.monitor"),
                  items: [
                    {
                      label: t("shell.page.overview"),
                      href: "/overview",
                      icon: Gauge,
                    },
                    {
                      label: t("shell.page.requests"),
                      href: "/requests",
                      icon: Activity,
                    },
                    {
                      label: t("shell.page.diagnostics"),
                      href: "/diagnostics",
                      icon: Stethoscope,
                    },
                  ],
                },
                {
                  title: t("shell.nav.section.models"),
                  items: [
                    {
                      label: t("shell.page.models"),
                      href: "/models",
                      icon: Box,
                    },
                  ],
                },
                {
                  title: t("shell.nav.section.develop"),
                  items: [
                    {
                      label: t("shell.page.playground"),
                      href: "/playground",
                      icon: MessageSquare,
                    },
                    {
                      label: t("shell.page.studio"),
                      href: "/studio",
                      icon: Sparkles,
                    },
                    {
                      label: t("shell.page.agent"),
                      href: "/agent",
                      icon: Bot,
                    },
                    // wide screens have the docs link in the top bar
                    ...(wide
                      ? []
                      : [
                          {
                            label: t("shell.page.docs"),
                            href: "/docs",
                            icon: BookOpen,
                          },
                        ]),
                  ],
                },
                {
                  title: t("shell.nav.section.manage"),
                  items: [
                    {
                      label: t("shell.page.settings"),
                      href: "/settings",
                      icon: SettingsIcon,
                    },
                  ],
                },
              ]}
              footer={
                <div className="safe-bottom">
                  <div className="mb-3 flex items-center justify-between gap-2 sm:hidden">
                    <LanguageSwitch variant="pill" />
                    <div className="flex items-center gap-1.5">
                      <IconButton
                        className="card inline-flex size-8 items-center justify-center rounded-full"
                        icon={<Search size={15} />}
                        label={t("shell.top.search")}
                        onClick={() => {
                          setMenu(false);
                          openPalette();
                        }}
                      />
                      {!wide && <NotificationCenter />}
                      <span data-theme-toggle>
                        <ThemeToggle variant="pill" align="left" />
                      </span>
                    </div>
                  </div>
                  <Suspense fallback={null}>
                    <ModelRail
                      models={loadedModels}
                      pending={engine.status == null}
                      note={engine.status ? staleText(engine) : null}
                    />
                  </Suspense>
                </div>
              }
            />
            <div
              data-chat={page === "playground" || page === "agent" || undefined}
              className={`relative flex h-dvh min-w-0 flex-col shell-column [--island-clear:0px] sm:[--island-clear:3.75rem] transition-[padding] duration-(--dur-slow) ease-(--ease-standard) ${collapsed ? "lg:pl-0" : "lg:pl-64"}`}
            >
              <header
                className={`shell-bar safe-top-4 safe-x pointer-events-none absolute inset-x-0 top-0 z-30 flex items-center gap-2 px-4 pt-4 transition-[left] duration-(--dur-slow) ease-(--ease-standard) sm:gap-4 lg:px-6 [&>*]:pointer-events-auto ${collapsed ? "lg:left-0" : "lg:left-64"}`}
                style={{ right: scrollbarW }}
              >
                <span className="relative inline-flex lg:hidden">
                  <IconButton
                    className="card bar-pill-icon inline-flex items-center justify-center rounded-full"
                    icon={<Menu size={20} />}
                    label={t("shell.nav.open")}
                    onClick={() => setMenu(true)}
                  />
                  {!wide && signals.unread > 0 && (
                    <span
                      aria-hidden="true"
                      data-testid="menu-unread-dot"
                      className="pointer-events-none absolute right-1.5 top-1.5 size-2 rounded-full bg-(--error)"
                    />
                  )}
                </span>
                {/* Reopen button: inert while the sidebar is open so the collapsed
                animation (max-w-0, opacity-0) cannot leave an invisible tab stop. */}
                <Button
                  variant="ghost"
                  type="button"
                  inert={!collapsed || undefined}
                  onClick={() => setCollapsed(false)}
                  aria-label={t("shell.nav.expand")}
                  className={`hidden shrink-0 items-center justify-center rounded-lg text-muted-foreground transition-[max-width,margin,padding,opacity,background-color,color] duration-(--dur-base) ease-(--ease-standard) hover:bg-muted hover:text-foreground lg:flex ${collapsed ? "card -ml-2 max-w-12 p-2 opacity-100" : "pointer-events-none -ml-4 max-w-0 overflow-hidden border-0 p-0 opacity-0"}`}
                >
                  <PanelLeftOpen size={18} className="shrink-0" />
                </Button>
                <Breadcrumb
                  aria-label={t("shell.nav.breadcrumb")}
                  className={`card bar-pill flex w-fit items-center overflow-hidden whitespace-nowrap px-3 max-sm:hidden ${deep ? "min-w-0" : "shrink-0"}`}
                >
                  <BreadcrumbList className="flex-nowrap gap-2 overflow-hidden sm:gap-2">
                    <BreadcrumbItem className="shrink-0">
                      <BreadcrumbLink href="#/overview">
                        {t("shell.brand.name")}
                      </BreadcrumbLink>
                    </BreadcrumbItem>
                    <BreadcrumbSeparator />
                    {crumbs.map((c, i) => (
                      <Fragment key={`${i}:${c.label}`}>
                        {i > 0 && <BreadcrumbSeparator />}
                        <BreadcrumbItem
                          className={deep ? "min-w-0" : "shrink-0"}
                        >
                          {c.href ? (
                            <BreadcrumbLink href={c.href}>
                              {c.label}
                            </BreadcrumbLink>
                          ) : (
                            <BreadcrumbPage className="truncate">
                              {c.label}
                            </BreadcrumbPage>
                          )}
                        </BreadcrumbItem>
                      </Fragment>
                    ))}
                  </BreadcrumbList>
                </Breadcrumb>
                {/* the title keeps its width: when the status pill beside it grows with its detail, flex shrinking the title moved the
                  pill's left edge (and the title's right edge) by up to 3.5 px under a burst; only the pill's own detail gives room */}
                <span className="flex min-w-0 shrink-0 sm:hidden">
                  <span
                    className="card bar-pill inline-flex min-w-0 items-center rounded-full px-3 text-sm font-semibold"
                    data-testid="mobile-title"
                  >
                    {pageTitle(page)}
                  </span>
                </span>
                {/* Phone: the status pill follows the title pill, as the live pill follows the breadcrumb on a desktop:
                  its left edge is fixed, so a changing text only moves its right edge. */}
                {!wide && (
                  <span className="flex min-w-0">
                    <FooterStatus engine={engine} connection={connection} />
                  </span>
                )}
                {page === "docs" && !wide && (
                  <Button
                    variant="ghost"
                    type="button"
                    data-testid="docs-ask-open"
                    aria-label={t("docs.ask.title")}
                    onClick={() => dispatchEvent(new Event("yunshu-docs-ask"))}
                    className="card bar-pill-icon ml-auto shrink-0 rounded-full"
                  >
                    <Sparkles size={14} aria-hidden="true" />
                  </Button>
                )}
                {/* The pill sits left, right after the breadcrumb: its width follows its text and only its
                  right edge moves, so nothing shifts when the phase or the numbers change. */}
                {wide && (
                  <LivePill
                    phase={engine.phase}
                    status={engine.status}
                    outage={engine.outage.kind}
                  />
                )}
                {wide && (
                  <div className="ml-auto flex shrink-0 items-center gap-1.5">
                    {page === "docs" && (
                      <Button
                        variant="ghost"
                        type="button"
                        data-testid="docs-ask-open"
                        onClick={() =>
                          dispatchEvent(new Event("yunshu-docs-ask"))
                        }
                        className="card bar-pill inline-flex items-center gap-1.5 rounded-full px-3 py-0 text-xs text-muted-foreground transition-colors hover:text-foreground"
                      >
                        <Sparkles size={13} aria-hidden="true" />
                        {t("docs.ask.title")}
                      </Button>
                    )}
                    <Button
                      variant="ghost"
                      type="button"
                      onClick={() => navigate("docs")}
                      data-testid="docs-link"
                      className={`card bar-pill inline-flex items-center gap-1.5 rounded-full px-3 py-0 text-xs transition-colors hover:text-foreground ${page === "docs" ? "text-foreground" : "text-muted-foreground"}`}
                    >
                      <BookOpen size={13} />
                      <span className="max-xl:sr-only">
                        {t("shell.page.docs")}
                      </span>
                    </Button>
                    <NotificationCenter />
                    <Button
                      variant="ghost"
                      type="button"
                      onClick={openPalette}
                      className="card bar-pill inline-flex items-center gap-1.5 rounded-full px-3 py-0 text-xs text-muted-foreground transition-colors hover:text-foreground"
                    >
                      <Search size={13} />
                      <span className="max-xl:sr-only">
                        {t("shell.top.search")}
                      </span>
                      <Kbd className="max-xl:hidden">⌘K</Kbd>
                    </Button>
                    <span className="bar-pill inline-flex items-center">
                      <LanguageSwitch variant="pill" />
                    </span>
                    <span
                      data-theme-toggle
                      className="bar-pill inline-flex items-center"
                    >
                      <ThemeToggle variant="pill" />
                    </span>
                  </div>
                )}
              </header>
              <AlertLayer
                engine={engine}
                showConnection={page !== "docs"}
                busyText={busy ? busyAction(busy) : null}
                notice={notice}
                onDismissNotice={() => setNotice(null)}
                onConfigure={() => navigate("settings")}
                onToken={unlock}
                onLoadAnother={
                  page === "models"
                    ? null
                    : () => go(routeHref("models", { action: "load" }))
                }
                stale={
                  engine.phase === "offline" &&
                  engine.status != null &&
                  ENGINE_PAGES.has(page)
                    ? Math.max(
                        0,
                        (staleNow - (engine.updatedAt ?? staleNow)) / 1000,
                      )
                    : null
                }
              />
              <main
                id="main-content"
                tabIndex={-1}
                className="flex min-h-0 flex-1 flex-col outline-none"
              >
                {(playgroundSeen || page === "playground") && (
                  <div
                    className={
                      page === "playground"
                        // a chat page is one surface, YunUI's --background, up to the window's top
                        ? "flex min-h-0 flex-1 flex-col bg-background pt-(--bar-clear)"
                        : "hidden"
                    }
                  >
                    <PageBoundary
                      page="playground"
                      onDocs={() => navigate("docs")}
                    >
                      <Suspense
                        fallback={
                          <PageFallback title={pageTitle("playground")} />
                        }
                      >
                        <Playground
                          key={connection.baseUrl}
                          active={page === "playground"}
                          connection={connection}
                          engine={engine}
                          initialModel={testModel}
                          onInitialModel={() => setTestModel("")}
                        />
                      </Suspense>
                    </PageBoundary>
                  </div>
                )}
                {(studioSeen || page === "studio") && (
                  <div
                    className={
                      page === "studio"
                        ? "flex min-h-0 flex-1 flex-col"
                        : "hidden"
                    }
                  >
                    <PageBoundary page="studio" onDocs={() => navigate("docs")}>
                      <Suspense
                        fallback={<PageFallback title={pageTitle("studio")} />}
                      >
                        <ScrollFade
                          ref={page === "studio" ? setPageScroller : undefined}
                          data-testid={
                            page === "studio" ? "page-scroll" : undefined
                          }
                          className={PAGE_SCROLL}
                        >
                          <div
                            data-page-wrap={page === "studio" ? "" : undefined}
                            onAnimationEnd={(e) => {
                              if (
                                e.target === e.currentTarget &&
                                e.animationName === "yunui-exit"
                              )
                                finishLeave();
                            }}
                            className={`${leaving && page === "studio" ? "motion-exit" : "yunui-fade-in"} mx-auto w-full max-w-7xl`}
                          >
                            <Studio
                              key={connection.baseUrl}
                              visible={page === "studio"}
                              connection={connection}
                              engine={engine}
                              sub={studioSub.current}
                              navigate={navigate}
                            />
                          </div>
                        </ScrollFade>
                      </Suspense>
                    </PageBoundary>
                  </div>
                )}
                <div
                  key={revision}
                  className={
                    page === "playground" || page === "studio"
                      ? "hidden"
                      : "flex min-h-0 flex-1 flex-col"
                  }
                >
                  <PageBoundary page={page} onDocs={() => navigate("docs")}>
                    <Suspense
                      fallback={<PageFallback title={pageTitle(page)} />}
                    >
                      {page === "agent" ? (
                        <Agent connection={connection} />
                      ) : page === "playground" || page === "studio" ? null : (
                        <ScrollFade
                          ref={setPageScroller}
                          data-testid="page-scroll"
                          className={PAGE_SCROLL}
                        >
                          <div
                            key={page}
                            data-page-wrap=""
                            onAnimationEnd={(e) => {
                              if (
                                e.target === e.currentTarget &&
                                e.animationName === "yunui-exit"
                              )
                                finishLeave();
                            }}
                            ref={startAtTop}
                            data-stale={
                              engine.phase === "offline" && DIM_PAGES.has(page)
                                ? ""
                                : undefined
                            }
                            className={`${leaving ? "motion-exit" : "yunui-fade-in"} mx-auto w-full max-w-7xl ${
                              engine.phase === "offline" &&
                              engine.status != null &&
                              DIM_PAGES.has(page)
                                ? "opacity-60"
                                : ""
                            }`}
                          >
                            <PageTabs
                              page={page}
                              sub={sub}
                              navigate={navigate}
                            />
                            {page === "diagnostics" && (
                              <Diagnostics
                                connection={connection}
                                engine={engine}
                              />
                            )}
                            {page === "overview" && (
                              <Dashboard
                                engine={engine}
                                connection={connection}
                                navigate={navigate}
                              />
                            )}
                            {page === "models" && (
                              <Models
                                engine={engine}
                                connection={connection}
                                perform={perform}
                                busy={busy}
                                selected={sub}
                                open={(id) => navigate("models", id)}
                                test={(id) => {
                                  setTestModel(id);
                                  navigate("playground");
                                }}
                              />
                            )}
                            {page === "requests" && (
                              <Requests
                                engine={engine}
                                connection={connection}
                                perform={perform}
                                busy={busy}
                              />
                            )}
                            {page === "settings" && (
                              <Settings
                                section={sub}
                                connection={connection}
                                save={save}
                                disabled={!!busy}
                                engine={engine}
                                perform={perform}
                              />
                            )}
                            {page === "api" && (
                              <ApiView
                                connection={connection}
                                engine={engine}
                              />
                            )}
                            {page === "logs" && (
                              <Logs connection={connection} />
                            )}
                            {page === "qa" && <Qa connection={connection} />}
                            {page === "keys" && (
                              <Keys
                                connection={connection}
                                useHere={(token) =>
                                  save({ ...connection, token })
                                }
                              />
                            )}
                            {page === "docs" && <Docs sub={sub} />}
                            {page === "cache" && (
                              <Cache connection={connection} engine={engine} />
                            )}
                            {page === "downloads" && (
                              <Downloads
                                connection={connection}
                                engine={engine}
                              />
                            )}
                          </div>
                        </ScrollFade>
                      )}
                    </Suspense>
                  </PageBoundary>
                </div>
              </main>
              {/* The status island floats over the page bottom instead of taking a row: pages keep their full
                height (the Playground panel reaches the bottom) and clear it with --island-clear. */}
              <footer
                className={`pointer-events-none absolute inset-x-0 bottom-0 z-20 transition-[left] duration-(--dur-slow) ease-(--ease-standard) [&>*]:pointer-events-auto ${collapsed ? "lg:left-0" : "lg:left-64"}`}
                data-testid="status-band"
              >
                {wide && (
                  <FooterStatus engine={engine} connection={connection} />
                )}
              </footer>
            </div>
            {askMounted && (
              <Suspense fallback={null}>
                <AskAI
                  initialQuestion={askSeed}
                  open={askOpen}
                  onClose={() => setAskOpen(false)}
                  connection={connection}
                />
              </Suspense>
            )}
            {(helpSeen || help) && (
              <Suspense fallback={null}>
                <ShortcutsSheet open={help} onClose={() => setHelp(false)} />
              </Suspense>
            )}
            <CommandPalette
              open={palette}
              onClose={closePalette}
              query={query}
              onQueryChange={setQuery}
              items={shown}
              labels={{
                placeholder: t("shell.cmd.placeholder"),
                title: t("shell.cmd.title"),
                close: t("shell.nav.close"),
              }}
              empty={
                <p className="p-4 text-sm text-muted-foreground">
                  {t("shell.cmd.empty")}
                </p>
              }
            />
          </div>
          {/* last, so its dialog is above what asked for it */}
          <ConfirmHost />
        </SignalsProvider>
      </YunUIProvider>
    </IconConnection.Provider>
  );
}

const BUSY_KINDS = [
  "load",
  "unload",
  "warmup",
  "pull",
  "copy",
  "delete",
] as const;
/** What the engine is busy doing, as a sentence start, from the action key (`load:<id>`). */
function busyAction(key: string) {
  const kind = BUSY_KINDS.find((k) => key.startsWith(`${k}:`)) ?? "cancel";
  return tr(`shell.busy.${kind}`);
}

/** Holds the page area while a route chunk loads; same box as a page, no spinner. A screen reader always has a page heading: the
 * target page's title as a visually hidden h1 (data-loading, so a test can tell it from the page's own heading). */
function PageFallback({ title }: { title: string }) {
  return (
    <div className="min-h-0 flex-1" aria-busy="true" data-testid="page-loading">
      <h1 className="sr-only" data-loading="">
        {t("shell.page.loading", { title })}
      </h1>
    </div>
  );
}
