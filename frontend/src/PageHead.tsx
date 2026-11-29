import type { ReactNode } from "react";
import {
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@yuhuanowo/yunui";
import { PageHeader } from "@yuhuanowo/yunui/patterns";
import { MoreHorizontal } from "lucide-react";
import { t } from "./i18n/index.ts";
import { useMinWidth } from "./ui";

export interface PageAction {
  key: string;
  label: ReactNode;
  icon?: ReactNode;
  onSelect?: () => void;
  disabled?: boolean;
  /** The one action a phone keeps next to the title; the others fold into the "..." menu. */
  primary?: boolean;
  /** The filled button (the page's main call to action); others are secondary buttons. */
  emphasis?: boolean;
  /** Replaces the button where the action is more than a click (a dialog trigger); a phone shows it only when primary. */
  node?: ReactNode;
}

/**
 * A page's heading and actions. From 640 px up it is YunUI's PageHeader with every action as a button.
 * On a phone the top bar and the page tabs already say which page this is, so the title stays for
 * screen readers only, the description is dropped, and the actions fit one row: the primary one stays,
 * the rest sit in a "..." menu.
 */
export function PageHead({
  title,
  description,
  actions = [],
}: {
  title: string;
  description?: string;
  actions?: PageAction[];
}) {
  const wide = useMinWidth(640);
  const button = (a: PageAction) =>
    a.node ?? (
      <Button
        key={a.key}
        size="sm"
        variant={a.emphasis ? undefined : "secondary"}
        disabled={a.disabled}
        onClick={a.onSelect}
      >
        {a.icon}
        {a.label}
      </Button>
    );
  if (wide)
    return (
      <PageHeader
        title={title}
        description={description}
        actions={
          actions.length ? (
            <div className="flex flex-wrap items-center gap-2">
              {actions.map((a) => (
                <span key={a.key} className="contents">
                  {button(a)}
                </span>
              ))}
            </div>
          ) : undefined
        }
      />
    );
  const kept = actions.filter((a) => a.primary);
  const folded = actions.filter((a) => !a.primary && a.onSelect);
  return (
    <div className="flex items-center justify-end gap-2 empty:hidden">
      <h1 className="sr-only">{title}</h1>
      {kept.map((a) => (
        <span key={a.key} className="contents">
          {button(a)}
        </span>
      ))}
      {folded.length > 0 && (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button
              data-testid="page-more"
              size="sm"
              variant="secondary"
              aria-label={t("shell.page.moreActions")}
            >
              <MoreHorizontal size={16} />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            {folded.map((a) => (
              <DropdownMenuItem
                key={a.key}
                disabled={a.disabled}
                onSelect={a.onSelect}
              >
                {a.icon}
                {a.label}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      )}
    </div>
  );
}
