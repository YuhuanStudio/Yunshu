import { askedForNewChat } from "./new-chat.ts";
import { LivePill } from "./LivePill";
import { HeldImage, IconConnection } from "./icon-connection";
import {
  Suspense,
  useSyncExternalStore,
  useEffect,
  useRef,
  useState,
  type AnchorHTMLAttributes,
  type ReactNode,
  useMemo,
} from "react";
import { BRAND_MARK_SRC } from "./BrandMark";
import { lazyPage, warmPages, lazyPart } from "./lazy-page";
import { breadcrumbTrail } from "./breadcrumb";
import {
  Alert,
  Button,
  IconButton,
  Kbd,
  Spinner,
  Toaster,
  useCommandPaletteShortcut,
  ScrollFade,
  ThemeToggle,
  NavTabs,
  ConfirmHost,
  ToolbarItem,
} from "@yuhuanowo/yunui";
import { AppShell, Sidebar } from "@yuhuanowo/yunui/patterns";
import { YunUIProvider } from "@yuhuanowo/yunui/adapters";
import {
  Moon,
  Search,
  Sparkles,
  Columns2,
  PanelRight,
  Sun,
  BookOpen,
} from "lucide-react";
import { useEngine } from "./useEngine";
import { tabTitle } from "./engineView";
import type { Connection } from "./api";
import { Crumbs, ShellFoot, ShellNav } from "./ShellNav";
import { getLook, subscribeLook } from "./look";

import { useDocTitle } from "./docs/title-store.ts";
import { ActionSlot } from "./PageHead";
import { useEngineDenied } from "./engine-denied.ts";
import { PageBoundary } from "./PageBoundary";
import { CallHost } from "./live/CallHost";
import { LanguageSwitch } from "./LanguageSwitch";
import {
  loadEngineMessages,
  loadSettingsMessages,
  loadStudioMessages,
  loadAgentMessages,
  loadWorkMessages,
  loadPlaygroundMessages,
  loadLogsMessages,
  loadQaMessages,
  has,
  loadPartMessages,
  loadModelMessages,
  t,
  tr,
  useLocale,
} from "./i18n/index.ts";
import { elapsed, modelLabel, useMinWidth, useNow, InSettings } from "./ui";
import { NotificationCenter } from "./NotificationCenter";
import { SignalsProvider, useShellSignals } from "./signals";
import { rememberedToken, rememberIfApplied } from "./token-store";
import {
  CHORDS,
  PAGES,
  topPage,
  HOME,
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

/** A part that says something of a model: its code and those words. */
const modelWords = async <T,>(part: Promise<T>): Promise<T> => {
  const [module] = await Promise.all([part, loadModelMessages()]);
  return module;
};
const ShellPalette = lazyPage(() => modelWords(import("./ShellPalette")));
const SettingsDialog = lazyPart(() => import("./SettingsDialog"));
/** A page of the engine: its code and the engine's words. */
const engineWords = async <T,>(page: Promise<T>): Promise<T> => {
  const [module] = await Promise.all([page, loadEngineMessages()]);
  return module;
};
const Dashboard = lazyPage(() =>
  engineWords(import("./Dashboard")).then((m) => ({ default: m.Dashboard })),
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
  engineWords(import("./Models")).then((m) => ({ default: m.Models })),
);
const Requests = lazyPage(() =>
  engineWords(import("./Requests")).then((m) => ({ default: m.Requests })),
);
const Settings = lazyPage(async () => {
  const [module] = await Promise.all([
    engineWords(import("./Settings")),
    loadSettingsMessages(),
  ]);
  return { default: module.Settings };
});
const ApiView = lazyPage(() =>
  engineWords(import("./ApiAccess")).then((m) => ({ default: m.ApiView })),
);
import {
  pendingKeyRequest,
  signOutAdminKeys,
  subscribeKeyRequest,
} from "./admin-key.ts";
import { operationResult } from "./operation-result";
const Diagnostics = lazyPage(() =>
  engineWords(import("./Diagnostics")).then((m) => ({
    default: m.Diagnostics,
  })),
);
const Playground = lazyPage(async () => {
  const [module] = await Promise.all([
    import("./Playground"),
    loadWorkMessages(),
    loadPlaygroundMessages(),
  ]);
  return { default: module.Playground };
});
const Agent = lazyPage(async () => {
  const [module] = await Promise.all([
    import("./Agent"),
    loadWorkMessages(),
    loadAgentMessages(),
    loadPlaygroundMessages(),
  ]);
  return { default: module.Agent };
});
const withWork = async <T,>(
  page: Promise<{ default: T }>,
  ...words: Parameters<typeof loadWorkMessages>
) => {
  const [module] = await Promise.all([page, loadWorkMessages(...words)]);
  return module;
};
const Projects = lazyPage(() => withWork(import("./Projects"), "projects"));
const Groups = lazyPage(() =>
  modelWords(withWork(import("./Groups"), "groups")),
);
const Notes = lazyPage(() => withWork(import("./Notes"), "notes"));
const Workbench = lazyPart(() => withWork(import("./Workbench"), "bench"));
const FooterStatus = lazyPart(() =>
  import("./FooterStatus").then((m) => ({ default: m.FooterStatus })),
);
const EngineSide = lazyPart(() => import("./EngineSide"));
const Inspector = lazyPart(() => withWork(import("./Inspector"), "bench"));
const SidebarLists = lazyPart(() =>
  withWork(import("./SidebarLists"), "projects"),
);
const Studio = lazyPage(async () => {
  const [module] = await Promise.all([
    import("./Studio"),
    loadStudioMessages(),
    loadPlaygroundMessages(),
  ]);
  return { default: module.Studio };
});
const Downloads = lazyPage(() => engineWords(import("./Downloads")));
const Cache = lazyPage(() => engineWords(import("./Cache")));
const Keys = lazyPage(() => engineWords(import("./Keys")));
const Docs = lazyPage(() => import("./Docs"));
const EngineGate = lazyPage(() => import("./EngineGate"));
const Logs = lazyPage(async () => {
  const [module] = await Promise.all([
    engineWords(import("./Logs")),
    loadLogsMessages(),
  ]);
  return { default: module.default };
});
const Qa = lazyPage(async () => {
  const [module] = await Promise.all([
    engineWords(import("./Qa")),
    loadQaMessages(),
  ]);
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
  projects: Projects,
  groups: Groups,
  notes: Notes,
  downloads: Downloads,
  cache: Cache,
  keys: Keys,
  docs: Docs,
  logs: Logs,
  qa: Qa,
})[parseRoute(location.hash).page as string]?.preload();
// i18n-keys: shell.page.
const pageTitle = (page: string) => tr(`shell.page.${page}`);
/** Settings come and go over a page that stays: nothing to fade. */
const overlaid = (a: Page, b: Page) =>
  topPage(a) === "settings" || topPage(b) === "settings";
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
  Image: HeldImage,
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
const AlertLayer = lazyPart(() => modelWords(import("./AlertLayer")));
/** The scrolling area of a page. */
const PAGE_SCROLL =
  "relative min-h-0 flex-1 overflow-y-scroll p-4 pb-[calc(var(--island-clear)+1rem)] [scrollbar-gutter:stable] lg:px-8 lg:pb-[calc(var(--island-clear)+1rem)] lg:pt-7";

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

/** Pages that draw their own list into the sidebar. */
/** The most actions an engine page has. */
const BAR_ACTIONS = 4;
const OWN_LIST = new Set<string>(["agent", "groups", "notes"]);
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
import { useTheme } from "next-themes";
import { THEME_COLOR } from "./theme-color";
import { setCalm } from "./calm-state.ts";
import { isCalm } from "./outage-view.ts";

export default function App() {
  const { resolvedTheme, setTheme } = useTheme();
  const dark = resolvedTheme !== "light";
  /** The palette's one-step switch: light <-> the zinc dark. Choosing among all four lives in the ThemeToggle. */
  const toggleTheme = () => setTheme(dark ? "light" : "dark");
  const locale = useLocale();
  const docTitle = useDocTitle();
  const [at, setRoute] = useState(route),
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
  useEffect(() => {
    const want = () => setPlaygroundSeen(true);
    addEventListener("yunshu-chat-wanted", want);
    return () => removeEventListener("yunshu-chat-wanted", want);
  }, []);
  // The Studio too: a generation or a video job goes on while another page is read.
  const [studioSeen, setStudioSeen] = useState(false);
  const studioSub = useRef<string | null>(null);
  const engine = useEngine(connection);
  // Settings (and its keys and API pages) open over the page you were on.
  const settingsOpen = topPage(at.page) === "settings";
  const under = useRef<{ page: Page; sub: string | null }>({
    page: HOME,
    sub: null,
  });
  if (!settingsOpen) under.current = at;
  const { page, sub } = under.current;
  const [sideSlot, setSideSlot] = useState<HTMLElement | null>(null);
  const [barTitle, setBarTitle] = useState<HTMLElement | null>(null);
  const [barActions, setBarActions] = useState<HTMLElement | null>(null);
  // The chat page draws its conversations into the sidebar; until it is open, a light list stands there.
  const [bench, setBench] = useState(false);
  const [inspect, setInspect] = useState(false);
  const look = useSyncExternalStore(subscribeLook, getLook);
  const chatting = page === "playground" || page === "agent";
  const engineArea = topPage(page) === "overview";
  const denied = useEngineDenied(connection, engineArea);
  // the way out of the engine's pages leads to the page you came from
  const cameFrom = useRef(`/${HOME}`);
  if (!engineArea && page !== "docs")
    cameFrom.current = `/${page}${sub ? `/${encodeURIComponent(sub)}` : ""}`;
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
  // names beside the toolbar's glyphs, where there is room for them
  const named = useMinWidth(1000);
  const roomy = useMinWidth(1280);
  // from here the sidebar stands beside the page; under it, it is a drawer
  const desk = useMinWidth(1024);
  // under it, or narrowed to its icons, a page keeps its own list
  const listSlot = desk && !collapsed ? sideSlot : null;
  // and the drawer of a narrow screen holds that list as well
  const inDrawer = {
    drawer: desk ? null : sideSlot,
    onNavigate: () => setMenu(false),
  };
  const [actionSlots, setActionSlots] = useState<readonly HTMLElement[] | null>(
    null,
  );
  /** The places of the page's actions in the bar, in their order; an empty one is not seen. */
  const placeAction = useMemo(() => {
    const placed: (HTMLElement | null)[] = [];
    return Array.from(
      { length: BAR_ACTIONS },
      (_, i) => (el: HTMLElement | null) => {
        placed[i] = el;
        const all = placed.filter((x) => x !== null);
        setActionSlots(all.length === BAR_ACTIONS ? all : null);
      },
    );
  }, []);
  const [askOpen, setAskOpen] = useState(false);
  const [askSeed, setAskSeed] = useState("");
  const [askMounted, setAskMounted] = useState(false);
  const openAsk = (query: string) => {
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
  // The palette's chunk warms at idle (lazyPage) and stays mounted once opened, so its close animation runs.
  const [palette, setPalette] = useState(false);
  const [paletteSeen, setPaletteSeen] = useState(false);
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
    setPaletteSeen(true);
    setPalette(true);
  };
  const closePalette = () => {
    setPalette(false);
    const opener = paletteOpener.current;
    paletteOpener.current = null;
    paletteFocusTimer.current = setTimeout(() => {
      if (opener?.isConnected) opener.focus();
      else document.getElementById("main-content")?.focus();
    }, 0);
  };
  useCommandPaletteShortcut(openPalette);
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
              page: pageTitle(at.page),
              brand: t("shell.brand.name"),
            })
          : tabTitle(engine.status, pageTitle(at.page));
    };
    const key = `${engine.phase}|${at.page}|${locale}`;
    const wait = 1000 - (Date.now() - titleAt.current.at);
    if (key !== titleAt.current.key || wait <= 0) {
      titleAt.current.key = key;
      write();
      return;
    }
    const id = setTimeout(write, wait);
    return () => clearTimeout(id);
  }, [engine.status, engine.phase, at.page, locale]);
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
      if (e.metaKey && !e.altKey && !e.ctrlKey && e.key === ",") {
        e.preventDefault();
        go("#/settings");
        return;
      }
      if (e.altKey && !e.metaKey && !e.ctrlKey && e.code === "KeyN") {
        e.preventDefault();
        askedForNewChat();
        go(routeHref("playground", { action: "new" }));
        return;
      }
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
  // The route as last applied: navigate() sets it before the hashchange it causes, so that echo is ignored.
  useEffect(() => {
    const id = setTimeout(warmPages, 1500);
    return () => clearTimeout(id);
  }, []);
  const crumbs = breadcrumbTrail(page, sub, {
    doc: docTitle,
    model: modelLabel,
  });
  // (a model's own page keeps its way back)
  const deep = page === "models" && !!sub;
  if (page === "playground" && !playgroundSeen) setPlaygroundSeen(true);
  if (page === "studio") {
    studioSub.current = sub;
    if (!studioSeen) setStudioSeen(true);
  }
  const routeRef = useRef(at);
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
      if (next.page !== cur.page && !overlaid(next.page, cur.page))
        changePage(apply);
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
    if (p !== from && !overlaid(p as Page, from)) changePage(apply);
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
          <CallHost connection={connection} engine={engine} page={page} />
          <AdminKeyPrompt />
          <AppShell
            // the column below is the page's height and scrolls inside itself
            contentMaxWidth="none"
            contentPadding={0}
            drawerOpen={menu}
            onDrawerOpenChange={setMenu}
            collapsed={collapsed}
            onCollapsedChange={setCollapsed}
            collapseMode="rail"
            skipLabel={t("shell.nav.skip")}
            menuLabel={t("shell.nav.open")}
            menuBadge={!wide && signals.unread > 0}
            expandLabel={t("shell.nav.expand")}
            toolsLabel={t("shell.nav.tools")}
            moreLabel={t("shell.page.moreActions")}
            sidebar={(drawer) => (
              <Sidebar
                {...drawer}
                appName="Yunshu"
                logoSrc={BRAND_MARK_SRC}
                border={false}
                ariaLabel={t("shell.nav.ariaLabel")}
                closeLabel={t("shell.nav.collapse")}
                expandLabel={t("shell.nav.expand")}
                homeHref={`/${HOME}`}
                sections={[]}
                railFooter={
                  <ShellFoot
                    rail
                    page={at.page}
                    phase={engine.phase}
                    status={engine.status}
                    outage={engine.outage.kind}
                    listed={engineArea}
                    onNavigate={() => setMenu(false)}
                  />
                }
                footer={
                  <div>
                    <div className="mb-2 flex items-center justify-between gap-2 sm:hidden">
                      <LanguageSwitch variant="pill" />
                      <div className="flex items-center gap-1.5">
                        <IconButton
                          icon={<Search size={16} />}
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
                    <ShellFoot
                      page={at.page}
                      phase={engine.phase}
                      status={engine.status}
                      outage={engine.outage.kind}
                      listed={engineArea}
                      onNavigate={() => setMenu(false)}
                    />
                  </div>
                }
              >
                {page === "docs" ? (
                  // On a docs page the console's own nav is the docs tree (the phone drawer too).
                  <Suspense fallback={null}>
                    <DocsNav
                      slug={sub || "index"}
                      onNavigate={() => setMenu(false)}
                    />
                  </Suspense>
                ) : engineArea ? (
                  <Suspense fallback={null}>
                    <EngineSide
                      page={page}
                      back={cameFrom.current}
                      onNavigate={() => setMenu(false)}
                    />
                  </Suspense>
                ) : (
                  <ShellNav
                    page={at.page}
                    wide={wide}
                    hidden={look.hidden}
                    onNavigate={() => setMenu(false)}
                  >
                    {(place, onProject) => (
                      <Suspense fallback={null}>
                        {OWN_LIST.has(page) ? (
                          <div ref={setSideSlot} className="h-full" />
                        ) : (
                          <SidebarLists
                            place={place}
                            onProject={onProject}
                            visit={page}
                            baseUrl={connection.baseUrl}
                            onNavigate={() => setMenu(false)}
                          />
                        )}
                      </Suspense>
                    )}
                  </ShellNav>
                )}
              </Sidebar>
            )}
            topStart={
              <>
                {chatting ? (
                  <span
                    ref={setBarTitle}
                    data-bar-slot=""
                    data-testid={wide ? undefined : "mobile-title"}
                    className="flex min-w-0 items-center"
                  />
                ) : (
                  <Crumbs crumbs={crumbs} title={pageTitle(page)} wide={wide} />
                )}
                {wide ? (
                  <LivePill
                    phase={engine.phase}
                    status={engine.status}
                    outage={engine.outage.kind}
                  />
                ) : engineArea ? (
                  <Suspense fallback={null}>
                    <FooterStatus engine={engine} connection={connection} />
                  </Suspense>
                ) : null}
              </>
            }
            topEnd={
              wide || chatting || engineArea || page === "docs" ? (
                <>
                  {engineArea &&
                    placeAction.map((ref, i) => (
                      <span
                        key={`action${i}`}
                        ref={ref}
                        data-bar-slot=""
                        data-testid="page-action"
                        className="flex min-w-0 items-center"
                      />
                    ))}
                  {chatting && (
                    <span
                      ref={setBarActions}
                      data-bar-slot=""
                      className="flex items-center"
                    />
                  )}
                  {wide && chatting && (
                    <ToolbarItem
                      icon={<Columns2 />}
                      label={t("shell.top.workbench")}
                      showLabel={named}
                      pressed={bench}
                      priority={2}
                      data-testid="workbench-toggle"
                      onClick={() => setBench((v) => !v)}
                    />
                  )}
                  {wide && chatting && (
                    <ToolbarItem
                      icon={<PanelRight />}
                      label={t("shell.top.inspector")}
                      showLabel={named}
                      pressed={inspect}
                      priority={2}
                      data-testid="inspector-toggle"
                      onClick={() => setInspect((v) => !v)}
                    />
                  )}
                  {page === "docs" && (
                    <ToolbarItem
                      icon={<Sparkles />}
                      label={t("docs.ask.title")}
                      showLabel={wide}
                      priority={2}
                      data-testid="docs-ask-open"
                      onClick={() =>
                        dispatchEvent(new Event("yunshu-docs-ask"))
                      }
                    />
                  )}
                  {wide && (
                    <ToolbarItem
                      icon={<BookOpen />}
                      label={t("shell.page.docs")}
                      showLabel={!chatting && roomy}
                      priority={1}
                      aria-current={page === "docs" ? "page" : undefined}
                      className={page === "docs" ? "text-foreground" : ""}
                      data-testid="docs-link"
                      onClick={() => navigate("docs")}
                    />
                  )}
                  {wide && <NotificationCenter />}
                  {wide && (
                    <ToolbarItem
                      icon={<Search />}
                      label={t("shell.top.search")}
                      showLabel={roomy}
                      priority={3}
                      onClick={openPalette}
                    >
                      {roomy ? <Kbd>⌘K</Kbd> : null}
                    </ToolbarItem>
                  )}
                  {wide && (
                    <span className="inline-flex items-center">
                      <LanguageSwitch variant="icon" />
                    </span>
                  )}
                  {wide && (
                    <span
                      data-theme-toggle
                      className="inline-flex items-center"
                    >
                      <ThemeToggle />
                    </span>
                  )}
                </>
              ) : undefined
            }
          >
            {/* The page's room: everything under the top bar, to the window's foot (the safe area is each page's own). */}
            <div className="relative h-[calc(100dvh-var(--app-top)-var(--app-bottom))]">
              <div
                data-chat={
                  page === "playground" || page === "agent" || undefined
                }
                className={`shell-column absolute inset-x-0 top-0 -bottom-(--app-bottom) flex min-w-0 flex-col [--island-clear:0px] ${engineArea ? "sm:[--island-clear:2.5rem]" : ""}`}
              >
                <div className="relative flex min-h-0 flex-1 flex-row lg:gap-2">
                  <ActionSlot.Provider
                    value={engineArea ? actionSlots : undefined}
                  >
                    <InSettings.Provider value={engineArea}>
                      <div
                        className="shell-panel relative flex min-h-0 min-w-0 flex-1 overflow-hidden"
                        data-open={engineArea || undefined}
                        // figures and tables: YunUI's compact scale, on these pages only
                        data-yunui-density={engineArea ? "compact" : undefined}
                      >
                        <div className="flex min-h-0 min-w-0 flex-1 flex-col">
                          {(playgroundSeen || page === "playground") && (
                            <div
                              className={
                                page === "playground"
                                  ? // a chat page is one surface, YunUI's --background, up to the panel's top
                                    "flex min-h-0 flex-1 flex-col bg-background"
                                  : "hidden"
                              }
                            >
                              <PageBoundary
                                page="playground"
                                onDocs={() => navigate("docs")}
                              >
                                <Suspense
                                  fallback={
                                    <PageFallback
                                      title={pageTitle("playground")}
                                    />
                                  }
                                >
                                  <Playground
                                    key={connection.baseUrl}
                                    active={page === "playground"}
                                    barTitle={barTitle}
                                    barActions={barActions}
                                    onShow={() => {
                                      navigate("playground");
                                    }}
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
                              <PageBoundary
                                page="studio"
                                onDocs={() => navigate("docs")}
                              >
                                <Suspense
                                  fallback={
                                    <PageFallback title={pageTitle("studio")} />
                                  }
                                >
                                  <ScrollFade
                                    data-testid={
                                      page === "studio"
                                        ? "page-scroll"
                                        : undefined
                                    }
                                    className={PAGE_SCROLL}
                                  >
                                    <div
                                      data-page-wrap={
                                        page === "studio" ? "" : undefined
                                      }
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
                            <PageBoundary
                              page={page}
                              onDocs={() => navigate("docs")}
                            >
                              <Suspense
                                fallback={
                                  <PageFallback title={pageTitle(page)} />
                                }
                              >
                                {page === "agent" ? (
                                  <Agent
                                    connection={connection}
                                    chatSlot={sideSlot}
                                    barTitle={barTitle}
                                    barActions={barActions}
                                    models={engine.status?.models}
                                  />
                                ) : page === "groups" ? (
                                  <Groups
                                    connection={connection}
                                    models={engine.status?.models}
                                    slot={listSlot}
                                    {...inDrawer}
                                  />
                                ) : page === "notes" ? (
                                  <Notes slot={listSlot} {...inDrawer} />
                                ) : page === "playground" ||
                                  page === "studio" ? null : (
                                  <ScrollFade
                                    data-testid="page-scroll"
                                    // the status islands float over the end of an engine page: no haze under them
                                    depth={engineArea ? 0 : undefined}
                                    className={`${PAGE_SCROLL} @container/page ${engineArea ? "lg:px-[2rem]! lg:pt-[1.75rem]!" : ""}`}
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
                                        engine.phase === "offline" &&
                                        DIM_PAGES.has(page)
                                          ? ""
                                          : undefined
                                      }
                                      className={`${leaving ? "motion-exit" : "yunui-fade-in"} mx-auto w-full ${page === "projects" ? "max-w-4xl" : "max-w-7xl"} ${
                                        engine.phase === "offline" &&
                                        engine.status != null &&
                                        DIM_PAGES.has(page)
                                          ? "opacity-60"
                                          : ""
                                      }`}
                                    >
                                      {engineArea && denied ? (
                                        <EngineGate
                                          baseUrl={connection.baseUrl}
                                        />
                                      ) : (
                                        <>
                                          {page === "projects" && <Projects />}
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
                                              open={(id) =>
                                                navigate("models", id)
                                              }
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
                                          {page === "logs" && (
                                            <Logs connection={connection} />
                                          )}
                                          {page === "qa" && (
                                            <Qa connection={connection} />
                                          )}
                                          {page === "docs" && (
                                            <Docs sub={sub} />
                                          )}
                                          {page === "cache" && (
                                            <Cache
                                              connection={connection}
                                              engine={engine}
                                            />
                                          )}
                                          {page === "downloads" && (
                                            <Downloads
                                              connection={connection}
                                              engine={engine}
                                            />
                                          )}
                                        </>
                                      )}
                                    </div>
                                  </ScrollFade>
                                )}
                              </Suspense>
                            </PageBoundary>
                          </div>
                          <Suspense fallback={null}>
                            <AlertLayer
                              engine={engine}
                              showConnection={page !== "docs"}
                              busyText={
                                busy && !settingsOpen ? busyAction(busy) : null
                              }
                              // the settings are a window over this layer: what is said while they are open is said in them
                              notice={settingsOpen ? null : notice}
                              onDismissNotice={() => setNotice(null)}
                              onConfigure={() => navigate("settings")}
                              onToken={unlock}
                              onLoadAnother={
                                page === "models"
                                  ? null
                                  : () =>
                                      go(
                                        routeHref("models", { action: "load" }),
                                      )
                              }
                              stale={
                                engine.phase === "offline" &&
                                engine.status != null &&
                                ENGINE_PAGES.has(page)
                                  ? Math.max(
                                      0,
                                      (staleNow -
                                        (engine.updatedAt ?? staleNow)) /
                                        1000,
                                    )
                                  : null
                              }
                            />
                          </Suspense>
                        </div>
                      </div>
                      {bench && chatting && wide && (
                        <Suspense fallback={null}>
                          <Workbench onClose={() => setBench(false)} />
                        </Suspense>
                      )}
                      {inspect && chatting && wide && (
                        <Suspense fallback={null}>
                          <Inspector onClose={() => setInspect(false)} />
                        </Suspense>
                      )}
                    </InSettings.Provider>
                  </ActionSlot.Provider>
                </div>
                {/* The status band stands on the engine's own pages only. It floats over their bottom; they clear it with
                  --island-clear. */}
                {engineArea && (
                  <footer
                    className="pointer-events-none absolute inset-x-0 bottom-0 z-20 lg:bottom-2 lg:right-2 [&>*]:pointer-events-auto"
                    data-testid="status-band"
                  >
                    {wide && (
                      <Suspense fallback={null}>
                        <FooterStatus engine={engine} connection={connection} />
                      </Suspense>
                    )}
                  </footer>
                )}
              </div>
            </div>
          </AppShell>
          {settingsOpen && (
            <Suspense fallback={null}>
              <SettingsDialog
                page={at.page}
                sub={at.sub}
                navigate={navigate}
                onClose={() => navigate(page, sub)}
              >
                {(notice || busy) && (
                  <div className="sticky top-0 z-10 mb-4">
                    <Alert
                      role="status"
                      variant={notice?.error ? "error" : "neutral"}
                    >
                      {notice?.text ?? (busy ? busyAction(busy) : null)}
                    </Alert>
                  </div>
                )}
                <PageBoundary
                  key={`${revision}:${at.page}`}
                  page={at.page}
                  onDocs={() => navigate("docs")}
                >
                  <Suspense
                    fallback={<PageFallback title={pageTitle(at.page)} />}
                  >
                    {at.page === "settings" && (
                      <Settings
                        section={at.sub}
                        connection={connection}
                        save={save}
                        disabled={!!busy}
                        engine={engine}
                        perform={perform}
                      />
                    )}
                    {at.page === "api" && (
                      <ApiView connection={connection} engine={engine} />
                    )}
                    {at.page === "keys" && (
                      <Keys
                        connection={connection}
                        useHere={(token) => save({ ...connection, token })}
                      />
                    )}
                  </Suspense>
                </PageBoundary>
              </SettingsDialog>
            </Suspense>
          )}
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
          {(paletteSeen || palette) && (
            <Suspense fallback={null}>
              <ShellPalette
                open={palette}
                onClose={closePalette}
                engine={engine}
                baseUrl={connection.baseUrl}
                dark={dark}
                onAsk={openAsk}
                onHelp={openHelp}
                onTheme={toggleTheme}
                go={go}
              />
            </Suspense>
          )}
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
