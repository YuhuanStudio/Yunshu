import { Button } from "@yuhuanowo/yunui";
import { BookOpen } from "lucide-react";
import { t } from "../i18n/index.ts";
import { docHref } from "./data.ts";

/** A quiet link from a console page to the docs page that explains it. */
export function DocLink({
  slug,
  heading,
  label,
  className,
}: {
  slug: string;
  heading?: string;
  label: string;
  className?: string;
}) {
  return (
    <Button asChild variant="link" className={`w-fit ${className ?? ""}`}>
      <a
        href={docHref(slug, heading)}
        data-testid="doc-link"
        aria-label={`${t("docs.link.lead")}: ${label}`}
      >
        <BookOpen size={14} aria-hidden="true" />
        {label}
      </a>
    </Button>
  );
}
