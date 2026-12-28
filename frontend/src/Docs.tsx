import { lazyPart } from "./lazy-page";
import {
  Suspense,
  useEffect,
  useMemo,
  useState,
  type ComponentType,
} from "react";
import { Spinner } from "@yuhuanowo/yunui";
import { PageHeader } from "@yuhuanowo/yunui/patterns";
import { DocsBody, PageLastUpdate } from "fumadocs-ui/layouts/docs/page";
import { DocsProvider } from "./docs/provider";
import { PageActions } from "./docs/PageActions";
import "./docs/fumadocs.css";
import { t, useLocale, type Locale } from "./i18n/index.ts";
import { routeQuery } from "./route";
import { setDocTitle } from "./docs/title-store.ts";
import { docHref, loadToc, pageLoader, slugOf } from "./docs/data.ts";
import { mdxComponents } from "./docs/mdx-components";
import { TocAside, TocCompact } from "./docs/DocsToc";
import type { Node } from "fumadocs-core/page-tree";
import type { DocsToc } from "./docs/types.ts";

const ApiReference = lazyPart(() => import("./docs/ApiReference"));

type Loaded = {
  slug: string;
  locale: Locale;
  Page: ComponentType<{ components?: import("mdx/types").MDXComponents }>;
};

/** Every page in reading order (a folder's own page first), for the previous / next links. */
function flatten(nodes: Node[]): { slug: string; title: string }[] {
  return nodes.flatMap((node) => {
    if (node.type === "page")
      return [
        {
          slug: node.url.replace(/^\/docs\/?/, "") || "index",
          title: String(node.name),
        },
      ];
    if (node.type !== "folder") return [];
    return [
      ...(node.index
        ? [
            {
              slug: node.index.url.replace(/^\/docs\/?/, "") || "index",
              title: String(node.index.name),
            },
          ]
        : []),
      ...flatten(node.children),
    ];
  });
}

function DocsContent({ sub }: { sub: string | null }) {
  const locale = useLocale();
  const slug = slugOf(sub);
  const heading = routeQuery().get("h");
  const [toc, setToc] = useState<DocsToc | null>(null);
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let live = true;
    setFailed(false);
    loadToc(locale).then(
      (v) => live && setToc(v),
      () => live && setFailed(true),
    );
    return () => {
      live = false;
    };
  }, [locale]);

  const load = useMemo(() => pageLoader(slug, locale), [slug, locale]);
  useEffect(() => {
    setFailed(false);
    if (!load || slug === "api/reference") return;
    let live = true;
    load().then(
      (m) => live && setLoaded({ slug, locale, Page: m.default }),
      () => live && setFailed(true),
    );
    return () => {
      live = false;
    };
  }, [load, slug, locale]);

  const ready = loaded && loaded.slug === slug && loaded.locale === locale;
  useEffect(() => {
    if (!ready) return;
    if (!heading) {
      document.querySelector('[data-testid="page-scroll"]')?.scrollTo(0, 0);
      return;
    }
    // Code blocks and fonts settle after the first paint and move what is above the heading,
    // so the jump is repeated briefly instead of trusting the first layout.
    const go = () =>
      document.getElementById(heading)?.scrollIntoView({ block: "start" });
    go();
    const timers = [150, 500, 1200].map((ms) => setTimeout(go, ms));
    return () => timers.forEach(clearTimeout);
  }, [ready, slug, heading]);
  useEffect(() => {
    setDocTitle(
      slug === "api/reference"
        ? t("docs.nav.reference")
        : (toc?.pages[slug]?.title ?? null),
    );
    return () => setDocTitle(null);
  }, [toc, slug, locale]);
  const components = useMemo(() => mdxComponents(slug), [slug]);
  const info = toc?.pages[slug];
  const flat = useMemo(
    () => (toc ? flatten(toc.pageTree.children) : []),
    [toc],
  );

  if (toc && !info && slug !== "api/reference")
    return (
      <div data-testid="docs">
        <div role="status" className="max-w-xl space-y-3 py-10">
          <h1 className="heading-xl">{t("docs.notFound.title")}</h1>
          <p className="text-body">{t("docs.notFound.body")}</p>
          <a
            href={docHref("index")}
            className="text-sm font-medium underline underline-offset-4"
          >
            {t("docs.notFound.back")}
          </a>
        </div>
      </div>
    );

  const headings = (info?.headings ?? []).filter((h) => h.level <= 3);
  const reference = slug === "api/reference";
  const at = flat.findIndex((p) => p.slug === slug);
  const prev = at > 0 ? flat[at - 1] : null;
  const next = at >= 0 ? (flat[at + 1] ?? null) : null;

  return (
    <div
      data-testid="docs"
      className={
        reference
          ? ""
          : "grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_16rem] lg:gap-8"
      }
    >
      <article
        data-testid="docs-article"
        className="min-w-0 space-y-4"
        role={!toc ? (failed ? "alert" : "status") : undefined}
      >
        {!toc ? (
          failed ? (
            t("docs.error.body")
          ) : (
            <span className="flex items-center gap-2 py-10 text-sm text-muted-foreground">
              <Spinner className="size-4" />
              {t("docs.loading")}
            </span>
          )
        ) : reference ? (
          <Suspense fallback={<Spinner />}>
            <ApiReference />
          </Suspense>
        ) : failed ? (
          <div role="alert" className="space-y-2 py-6">
            <h1 className="heading-lg">{t("docs.error.title")}</h1>
            <p className="text-body">{t("docs.error.body")}</p>
          </div>
        ) : (
          <>
            {info && (
              <>
                <PageHeader title={info.title} description={info.description} />
                <PageActions slug={slug} />
                <TocCompact headings={headings} slug={slug} ready={!!ready} />
              </>
            )}
            {ready ? (
              <DocsBody>
                <Suspense fallback={null}>
                  <loaded.Page components={components} />
                </Suspense>
              </DocsBody>
            ) : (
              <div
                role="status"
                className="flex items-center gap-2 py-6 text-sm text-muted-foreground"
              >
                <Spinner className="size-4" />
                {t("docs.loading")}
              </div>
            )}
            {info?.lastUpdated && (
              <PageLastUpdate date={new Date(info.lastUpdated)} />
            )}
            {(prev || next) && (
              <nav
                aria-label={t("docs.pager")}
                className="grid grid-cols-2 gap-3 border-t border-border pt-4"
              >
                {prev ? (
                  <a
                    href={docHref(prev.slug)}
                    className="card card-interactive flex min-w-0 flex-col gap-0.5 p-3 text-sm"
                  >
                    <span className="text-xs text-muted-foreground">
                      {t("docs.prev")}
                    </span>
                    <span className="truncate font-medium">{prev.title}</span>
                  </a>
                ) : (
                  <span />
                )}
                {next ? (
                  <a
                    href={docHref(next.slug)}
                    className="card card-interactive flex min-w-0 flex-col gap-0.5 p-3 text-right text-sm"
                  >
                    <span className="text-xs text-muted-foreground">
                      {t("docs.next")}
                    </span>
                    <span className="truncate font-medium">{next.title}</span>
                  </a>
                ) : (
                  <span />
                )}
              </nav>
            )}
          </>
        )}
      </article>
      {!reference && toc && (
        <TocAside headings={headings} slug={slug} ready={!!ready} />
      )}
    </div>
  );
}

export default function Docs(props: { sub: string | null }) {
  return (
    <DocsProvider>
      <DocsContent {...props} />
    </DocsProvider>
  );
}
