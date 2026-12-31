import { useState } from "react";
import {
  Button,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  Card,
} from "@yuhuanowo/yunui";
import { SectionNav } from "@yuhuanowo/yunui/patterns";
import { ChevronDown } from "lucide-react";
import { t } from "../i18n";
import { docHref } from "./data";
import type { Heading } from "./types";

// Same small-caps label as the model page's quick facts.
const label = "text-xs text-muted-foreground font-medium";

type TocProps = { headings: Heading[]; slug: string; ready: boolean };

/** YunUI's in-page navigator over the page's headings: it follows the reader, and a press keeps the address. */
function Links({
  headings,
  slug,
  ready,
  onPick,
}: TocProps & { onPick?: () => void }) {
  const base = Math.min(...headings.map((h) => h.level));
  return (
    <SectionNav
      // the headings are watched once the page is drawn
      key={String(ready)}
      label={t("docs.toc.title")}
      items={headings.map((h) => ({
        id: h.id,
        label: h.text,
        level: h.level - base,
      }))}
      hrefFor={(id) => docHref(slug, id)}
      onNavigate={(id) => {
        history.replaceState(null, "", docHref(slug, id));
        onPick?.();
      }}
    />
  );
}

/** "On this page" in the model page's sticky quick-facts column (from 1024 px). */
export function TocAside(props: TocProps) {
  if (props.headings.length < 2) return null;
  return (
    <aside
      aria-label={t("docs.toc.title")}
      data-testid="docs-toc"
      className="hidden lg:sticky lg:top-20 lg:block"
    >
      <div className="max-h-[calc(100dvh-8rem)] space-y-2 overflow-y-auto border-l border-hairline pl-4">
        <h2 className={label}>{t("docs.toc.title")}</h2>
        <Links {...props} />
      </div>
    </aside>
  );
}

/** Under 1024 px: one compact control under the page title that opens the same list. */
export function TocCompact(props: TocProps) {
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
        <Card className="mt-2">
          <div className="p-3">
            <Links {...props} onPick={() => setOpen(false)} />
          </div>
        </Card>
      </CollapsibleContent>
    </Collapsible>
  );
}
