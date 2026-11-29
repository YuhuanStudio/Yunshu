import { useEffect, useState } from "react";
import {
  Button,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@yuhuanowo/yunui";
import { ChevronDown } from "lucide-react";
import { t } from "../i18n";
import { docHref } from "./data";
import type { Heading } from "./types";

// Same small-caps label as the model page's quick facts.
const label =
  "text-xs uppercase tracking-wide text-muted-foreground font-medium";

/** The heading the reader is at: the last one whose top has passed the bar under the console's top bar. */
function useActiveHeading(ids: string[], ready: boolean) {
  const [active, setActive] = useState<string | null>(null);
  const key = ids.join("|");
  useEffect(() => {
    const scroller = document.querySelector('[data-testid="page-scroll"]');
    if (!ready || !scroller || ids.length === 0) return;
    const update = () => {
      const line = scroller.getBoundingClientRect().top + 120;
      let current = ids[0];
      for (const id of ids) {
        const el = document.getElementById(id);
        if (el && el.getBoundingClientRect().top <= line) current = id;
      }
      setActive(current);
    };
    update();
    scroller.addEventListener("scroll", update, { passive: true });
    return () => scroller.removeEventListener("scroll", update);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, ready]);
  return active;
}

function Links({
  headings,
  slug,
  active,
  onPick,
}: {
  headings: Heading[];
  slug: string;
  active: string | null;
  onPick?: () => void;
}) {
  return (
    <ul className="space-y-0.5 text-sm">
      {headings.map((h) => (
        <li key={h.id}>
          <a
            href={docHref(slug, h.id)}
            onClick={onPick}
            aria-current={active === h.id ? "location" : undefined}
            style={{ paddingLeft: `${(h.level - 1) * 0.75}rem` }}
            className={`block rounded-md py-1 leading-snug transition-colors hover:text-foreground ${active === h.id ? "font-medium text-foreground" : "text-muted-foreground"}`}
          >
            {h.text}
          </a>
        </li>
      ))}
    </ul>
  );
}

type TocProps = { headings: Heading[]; slug: string; ready: boolean };

function useShown({ headings, ready }: TocProps) {
  const active = useActiveHeading(
    headings.map((h) => h.id),
    ready,
  );
  const base = Math.min(...headings.map((h) => h.level));
  return {
    active,
    shown: headings.map((h) => ({ ...h, level: h.level - base + 1 })),
  };
}

/** "On this page" in the model page's sticky quick-facts column (from 1024 px). */
export function TocAside(props: TocProps) {
  const { active, shown } = useShown(props);
  if (props.headings.length < 2) return null;
  return (
    <aside
      aria-label={t("docs.toc.title")}
      data-testid="docs-toc"
      className="hidden lg:sticky lg:top-20 lg:block"
    >
      <div className="card max-h-[calc(100dvh-8rem)] space-y-3 overflow-y-auto p-5">
        <h2 className={label}>{t("docs.toc.title")}</h2>
        <Links headings={shown} slug={props.slug} active={active} />
      </div>
    </aside>
  );
}

/** Under 1024 px: one compact control under the page title that opens the same list. */
export function TocCompact(props: TocProps) {
  const { active, shown } = useShown(props);
  const [open, setOpen] = useState(false);
  if (props.headings.length < 2) return null;
  return (
    <Collapsible open={open} onOpenChange={setOpen} className="lg:hidden">
      <CollapsibleTrigger asChild>
        <Button
          variant="outline"
          size="sm"
          className="w-full justify-between"
          data-testid="docs-toc-compact"
        >
          {t("docs.toc.title")}
          <ChevronDown
            size={14}
            className={`transition-transform duration-(--dur-fast) ${open ? "rotate-180" : ""}`}
          />
        </Button>
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="card mt-2 p-3">
          <Links
            headings={shown}
            slug={props.slug}
            active={active}
            onPick={() => setOpen(false)}
          />
        </div>
      </CollapsibleContent>
    </Collapsible>
  );
}
