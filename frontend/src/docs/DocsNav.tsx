import { useEffect, useRef, useState } from "react";
import { ArrowLeft } from "lucide-react";
import type { Node } from "fumadocs-core/page-tree";
import { NavItem, type NavItemProps, Skeleton } from "@yuhuanowo/yunui";
import { t, useLocale } from "../i18n";
import { docHref, loadToc } from "./data";
import type { DocsToc } from "./types";

const slugOfUrl = (url: string) => url.replace(/^\/docs\/?/, "") || "index";

const isApiFolder = (node: Node) =>
  node.type === "folder" &&
  node.children.some(
    (c) => c.type === "page" && slugOfUrl(c.url) === "api/overview",
  );

/** One entry of the page tree as a row of YunUI's sidebar; a folder holds its pages and starts open. */
function rowOf(node: Node, slug: string): NavItemProps & { key?: string } {
  if (node.type !== "folder")
    return {
      label: String(node.name),
      href: node.type === "page" ? docHref(slugOfUrl(node.url)) : undefined,
      active: node.type === "page" && slugOfUrl(node.url) === slug,
    };
  return {
    label: String(node.name),
    defaultOpen: true,
    hiddenLabel: (n) => t("docs.nav.hidden", { n }),
    items: [
      ...node.children
        .filter((c) => c.type !== "separator")
        .map((c) => rowOf(c, slug)),
      // the generated reference is the last entry of the API folder, next to the guides it complements
      ...(isApiFolder(node)
        ? [
            {
              label: t("docs.nav.reference"),
              href: docHref("api/reference"),
              active: slug === "api/reference",
            },
          ]
        : []),
    ],
  };
}

/**
 * The docs tree as the console's own left navigation while a docs page is open (the Sidebar's
 * `children` slot, so the drawer on a phone holds the same tree). Rows use the console's nav-item style.
 */
export default function DocsNav({
  slug,
  onNavigate,
}: {
  slug: string;
  onNavigate: () => void;
}) {
  const locale = useLocale();
  const [toc, setToc] = useState<DocsToc | null>(null);
  useEffect(() => {
    let live = true;
    loadToc(locale).then(
      (v) => live && setToc(v),
      () => {},
    );
    return () => {
      live = false;
    };
  }, [locale]);
  // the open page's row is brought into view: the tree is longer than the sidebar
  const nav = useRef<HTMLElement>(null);
  useEffect(() => {
    const box = nav.current;
    const row = box?.querySelector('[aria-current="page"]');
    if (!box || !row) return;
    const at = row.getBoundingClientRect();
    const view = box.getBoundingClientRect();
    if (at.top < view.top || at.bottom > view.bottom - view.height / 3)
      box.scrollTop += at.top - view.top - view.height / 3;
  }, [toc, slug]);
  return (
    <nav
      ref={nav}
      aria-label={t("shell.page.docs")}
      data-testid="docs-nav"
      className="min-h-0 flex-1 overflow-y-auto px-3 py-3"
      // a link closes the drawer that holds the tree on a phone
      onClick={(e) => (e.target as Element).closest("a") && onNavigate()}
    >
      <NavItem
        href="#/playground"
        icon={<ArrowLeft size={18} strokeWidth={1.75} />}
        label={t("docs.nav.back")}
      />
      <div className="nav-section">{t("shell.page.docs")}</div>
      {toc ? (
        <>
          {toc.pageTree.children
            .filter((node) => node.type !== "separator")
            .map((node, i) => (
              <NavItem key={i} {...rowOf(node, slug)} />
            ))}
        </>
      ) : (
        <div className="space-y-2" aria-busy="true">
          {Array.from({ length: 6 }).map((_, i) => (
            <Skeleton key={i} className="h-9" />
          ))}
        </div>
      )}
    </nav>
  );
}
