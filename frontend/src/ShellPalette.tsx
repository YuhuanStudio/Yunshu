import { useEffect, useState } from "react";
import {
  CommandPalette,
  Kbd,
  StateMessage,
  type CommandPaletteItem,
} from "@yuhuanowo/yunui";
import {
  ArrowRight,
  BookOpen,
  Keyboard,
  Languages,
  MessageSquare,
  Moon,
  Pause,
  Play,
  Sparkles,
  Sun,
  Zap,
} from "lucide-react";
import { docHref } from "./docs/links.ts";
import type { SearchHit } from "./docs/types.ts";
import type { ChatHit } from "./find-words.ts";
import {
  LOCALES,
  LOCALE_NAMES,
  setLocale,
  t,
  tr,
  useLocale,
} from "./i18n/index.ts";
import { kindLabel } from "./model-activity";
import { PAGES, VERBS, routeHref } from "./route";
import { LocalModelIcon, modelLabel, sizeGb, type Engine } from "./ui";

/** The ⌘K palette: places, actions, models, conversations and the docs. */
export default function ShellPalette({
  open,
  onClose,
  engine,
  baseUrl,
  dark,
  onAsk,
  onHelp,
  onTheme,
  go,
}: {
  open: boolean;
  onClose: () => void;
  engine: Engine;
  baseUrl: string;
  dark: boolean;
  /** Ask the docs, with what was typed. */
  onAsk: (query: string) => void;
  onHelp: () => void;
  onTheme: () => void;
  go: (href: string) => void;
}) {
  const locale = useLocale();
  const [query, setQuery] = useState("");
  const close = () => {
    setQuery("");
    onClose();
  };
  // i18n-keys: shell.page.
  const pageTitle = (page: string) => tr(`shell.page.${page}`);
  const commands: CommandPaletteItem[] = [
    {
      icon: <Sparkles size={14} />,
      id: "docs-ask",
      title: t("docs.ask.title"),
      description: t("docs.ask.subtitle"),
      group: t("shell.cmd.docs"),
      onSelect: () => onAsk(query),
    },
    // a place is a link: ⌘-click opens it in a new tab
    ...PAGES.map((key) => ({
      id: "go:" + key,
      title: pageTitle(key),
      icon: <ArrowRight size={14} />,
      group: t("shell.cmd.go"),
      href: routeHref(key),
    })),
    ...VERBS.map((v) => ({
      id: "verb:" + v.id,
      // i18n-keys: shell.cmd.verb.
      title: tr(`shell.cmd.verb.${v.id}`),
      icon: <Zap size={14} />,
      group: t("shell.cmd.verbs"),
      onSelect: () => go(v.href),
    })),
    ...(engine.status?.models ?? []).map((m) => ({
      id: "model:" + m.id,
      title: modelLabel(m.id),
      icon: <LocalModelIcon id={m.id} size={14} />,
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
      onSelect: () => onHelp(),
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
      onSelect: () => onTheme(),
    },
  ];
  const q = query.trim().toLowerCase();
  // Docs search: the per-locale text index loads on the first query typed in the palette.
  const [docHits, setDocHits] = useState<SearchHit[]>([]);
  useEffect(() => {
    if (!open || q.length < 2) {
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
  }, [open, q, locale]);
  const docItems: CommandPaletteItem[] = docHits.map((h) => ({
    id: "doc:" + h.slug + (h.heading ? "#" + h.heading.id : ""),
    title: h.heading ? `${h.title} › ${h.heading.text}` : h.title,
    description: h.snippet,
    icon: <BookOpen size={14} />,
    group: t("shell.cmd.docs"),
    onSelect: () => go(docHref(h.slug, h.heading?.id)),
  }));
  // ⌘K also finds conversations, by name and by what was said.
  const [chatHits, setChatHits] = useState<ChatHit[]>([]);
  useEffect(() => {
    if (!open) return;
    return () => void import("./find-chats").then((m) => m.closeChats());
  }, [open]);
  useEffect(() => {
    if (!open || q.length < 2) {
      setChatHits([]);
      return;
    }
    let live = true;
    import("./find-chats")
      .then((m) => m.findChats(baseUrl, q))
      .then(
        (hits) => live && setChatHits(hits),
        () => live && setChatHits([]),
      );
    return () => {
      live = false;
    };
  }, [open, q, baseUrl]);
  const chatItems: CommandPaletteItem[] = chatHits.map((h) => ({
    id: "chat:" + h.id,
    title: h.title || t("shell.nav.newChat"),
    description: h.snippet,
    icon: <MessageSquare size={14} />,
    group: t("shell.page.playground"),
    onSelect: () =>
      go(
        routeHref("playground", {
          action: "open",
          chat: h.id,
          ...(h.message === undefined ? {} : { message: String(h.message) }),
        }),
      ),
  }));
  const listed = [
    ...chatItems,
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
            icon: <Sparkles size={14} />,
            description: t("docs.ask.subtitle"),
            group: t("shell.cmd.docs"),
            onSelect: () => onAsk(query),
          },
        ]
      : []),
  ];
  // The palette renders one section per run of the same group, keyed by the group name: Ask AI (a docs command) at
  // the top and the docs hits at the end made two "Docs" sections with one key. Keep each group's items together, in
  // the order the groups first appear.
  const groupOrder = [...new Set(listed.map((c) => c.group))];
  const shown = groupOrder.flatMap((g) => listed.filter((c) => c.group === g));
  return (
    <CommandPalette
      open={open}
      onClose={close}
      query={query}
      onQueryChange={setQuery}
      items={shown}
      footer={
        <span className="flex items-center gap-3.5">
          <span className="flex items-center gap-1.5">
            <Kbd>↑↓</Kbd>
            {t("shell.cmd.move")}
          </span>
          <span className="flex items-center gap-1.5">
            <Kbd>↵</Kbd>
            {t("shell.cmd.open")}
          </span>
          <span className="flex items-center gap-1.5">
            <Kbd>esc</Kbd>
            {t("shell.keys.close")}
          </span>
        </span>
      }
      labels={{
        placeholder: t("shell.cmd.placeholder"),
        title: t("shell.cmd.title"),
        close: t("shell.keys.close"),
      }}
      empty={<StateMessage size="line" title={t("shell.cmd.empty")} />}
    />
  );
}
