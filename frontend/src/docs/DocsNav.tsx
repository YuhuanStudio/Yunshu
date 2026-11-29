import { useEffect, useState } from "react";
import { ArrowLeft, ChevronDown } from "lucide-react";
import type { Node } from "fumadocs-core/page-tree";
import { t, useLocale } from "../i18n";
import { docHref, loadToc } from "./data";
import type { DocsToc } from "./types";

const slugOfUrl = (url: string) => url.replace(/^\/docs\/?/, "") || "index";

function contains(node: Node, slug: string): boolean {
  if (node.type === "page") return slugOfUrl(node.url) === slug;
  if (node.type !== "folder") return false;
  return (
    (node.index != null && slugOfUrl(node.index.url) === slug) ||
    node.children.some((c) => contains(c, slug))
  );
}

const indent = (depth: number) => ({
  paddingLeft: `${1.25 + depth * 0.75}rem`,
});

/** The generated reference is the last entry of the API folder, next to the guides it complements. */
function ReferenceLink({
  slug,
  depth,
  onNavigate,
}: {
  slug: string;
  depth: number;
  onNavigate: () => void;
}) {
  const active = slug === "api/reference";
  return (
    <a
      href={docHref("api/reference")}
      className={`nav-item ${active ? "active" : ""}`}
      style={indent(depth)}
      aria-current={active ? "page" : undefined}
      onClick={onNavigate}
    >
      <span className="nav-state-indicator" data-active={active || undefined} aria-hidden="true" />
      <span className="min-w-0 flex-1 truncate">{t("docs.nav.reference")}</span>
    </a>
  );
}

const isApiFolder = (node: Node) =>
  node.type === "folder" &&
  (node.$ref?.folder === "api" ||
    node.children.some(
      (c) => c.type === "page" && slugOfUrl(c.url) === "api/overview",
    ));

function Branch({
  node,
  slug,
  depth,
  onNavigate,
}: {
  node: Node;
  slug: string;
  depth: number;
  onNavigate: () => void;
}) {
  const within = contains(node, slug) || (slug === "api/reference" && isApiFolder(node));
  // top-level folders start open (the tree is two levels deep); deeper ones open for the current page
  const [open, setOpen] = useState(within || depth === 0);
  useEffect(() => {
    if (within) setOpen(true);
  }, [within]);
  if (node.type === "separator") return null;
  if (node.type === "page") {
    const active = slugOfUrl(node.url) === slug;
    return (
      <a
        href={docHref(slugOfUrl(node.url))}
        className={`nav-item ${active ? "active" : ""}`}
        style={indent(depth)}
        aria-current={active ? "page" : undefined}
        onClick={onNavigate}
      >
        <span className="nav-state-indicator" data-active={active || undefined} aria-hidden="true" />
        <span className="min-w-0 flex-1 truncate">{String(node.name)}</span>
      </a>
    );
  }
  const index = node.index ? slugOfUrl(node.index.url) : null;
  const active = index === slug;
  return (
    <div>
      <div className="flex items-center">
        {index ? (
          <a
            href={docHref(index)}
            className={`nav-item min-w-0 flex-1 ${active ? "active" : ""}`}
            style={indent(depth)}
            aria-current={active ? "page" : undefined}
            onClick={onNavigate}
          >
            <span className="nav-state-indicator" data-active={active || undefined} aria-hidden="true" />
            <span className="min-w-0 flex-1 truncate">{String(node.name)}</span>
          </a>
        ) : (
          <button
            type="button"
            className="nav-item min-w-0 flex-1 text-left"
            style={indent(depth)}
            aria-expanded={open}
            onClick={() => setOpen((v) => !v)}
          >
            <span className="min-w-0 flex-1 truncate">{String(node.name)}</span>
            <ChevronDown
              size={14}
              className={`shrink-0 text-muted-foreground transition-transform duration-(--dur-fast) ${open ? "" : "-rotate-90"}`}
            />
          </button>
        )}
        {index && (
          <button
            type="button"
            className="mr-1 inline-flex size-8 shrink-0 items-center justify-center rounded-lg text-muted-foreground hover:bg-muted hover:text-foreground"
            aria-expanded={open}
            aria-label={String(node.name)}
            onClick={() => setOpen((v) => !v)}
          >
            <ChevronDown
              size={14}
              className={`transition-transform duration-(--dur-fast) ${open ? "" : "-rotate-90"}`}
            />
          </button>
        )}
      </div>
      {open && (
        <div>
          {node.children.map((child, i) => (
            <Branch
              key={i}
              node={child}
              slug={slug}
              depth={depth + 1}
              onNavigate={onNavigate}
            />
          ))}
          {isApiFolder(node) && (
            <ReferenceLink slug={slug} depth={depth + 1} onNavigate={onNavigate} />
          )}
        </div>
      )}
    </div>
  );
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
  return (
    <nav
      aria-label={t("shell.page.docs")}
      data-testid="docs-nav"
      className="min-h-0 flex-1 overflow-y-auto px-3 py-3"
    >
      <a href="#/overview" className="nav-item" onClick={onNavigate}>
        <ArrowLeft size={18} strokeWidth={1.75} className="shrink-0" />
        <span className="min-w-0 flex-1 truncate">{t("docs.nav.back")}</span>
      </a>
      <div className="nav-section">{t("shell.page.docs")}</div>
      {toc ? (
        <>
          {toc.pageTree.children.map((node, i) => (
            <Branch key={i} node={node} slug={slug} depth={0} onNavigate={onNavigate} />
          ))}
        </>
      ) : (
        <div className="space-y-2" aria-busy="true">
          {Array.from({ length: 6 }).map((_, i) => (
            <div key={i} className="skeleton h-9 rounded-lg" />
          ))}
        </div>
      )}
    </nav>
  );
}
