import { createContext, useContext, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Button } from "@yuhuanowo/yunui";
import { GroupLabel, PageHeader } from "@yuhuanowo/yunui/patterns";
import { t } from "./i18n/index.ts";
import { InSettings, useMinWidth } from "./ui";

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

/** On the engine's pages the row of pages already names this one: the heading is for screen readers and the actions stand
 *  at the end of that row (null until it is drawn). Undefined elsewhere. */
export const ActionSlot = createContext<HTMLElement | null | undefined>(
  undefined,
);

/**
 * A page's heading and actions, as YunUI's PageHeader with the actions as a list: every button where there is room, the
 * primary ones and a "More" menu where there is not. On a phone the top bar and the page tabs already say which page
 * this is, so the title stays for screen readers only and the description is dropped.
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
  const buttons = () =>
    actions.map((a) => (
      <span key={a.key} className="contents">
        {button(a)}
      </span>
    ));
  const slot = useContext(ActionSlot);
  const inSettings = useContext(InSettings);
  if (slot !== undefined && wide)
    return (
      <>
        <h1 className="sr-only">{title}</h1>
        {slot && actions.length > 0 && createPortal(buttons(), slot)}
      </>
    );
  // A settings section is headed as the others in that window are, not as a page of its own.
  if (wide && inSettings)
    return (
      <GroupLabel
        as="h1"
        title={title}
        description={description}
        action={
          actions.length ? (
            <div className="flex flex-wrap items-center gap-2">{buttons()}</div>
          ) : undefined
        }
      />
    );
  // an action that is more than a press (a dialog's own trigger) cannot go into the list: it stands beside it
  const own = actions.filter((a) => a.node && (wide || a.primary));
  const header = (
    <PageHeader
      className="min-w-0 flex-1"
      title={wide ? title : <span className="sr-only">{title}</span>}
      description={wide ? description : undefined}
      moreLabel={t("shell.page.moreActions")}
      actions={actions
        .filter((a) => !a.node && (a.onSelect || a.primary))
        .map((a) => ({
          key: a.key,
          label: a.label as string,
          icon: a.icon,
          onSelect: a.onSelect,
          disabled: a.disabled,
          primary: a.primary,
        }))}
    />
  );
  return own.length ? (
    <div className="flex items-start gap-2">
      {header}
      {own.map((a) => (
        <span key={a.key} className="contents">
          {a.node}
        </span>
      ))}
    </div>
  ) : (
    header
  );
}
