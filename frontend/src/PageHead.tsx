import { createContext, useContext, type ReactNode } from "react";
import { createPortal } from "react-dom";
import {
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  ToolbarItem,
} from "@yuhuanowo/yunui";
import { MoreHorizontal } from "lucide-react";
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

/** On the engine's pages the top bar names the page already: the heading is for screen readers and the actions stand in
 *  that bar, a place for each (null until they are drawn). Undefined elsewhere. */
export const ActionSlot = createContext<
  readonly HTMLElement[] | null | undefined
>(undefined);

/**
 * The actions in the top bar, each a capsule of its own as the bar's other items are: with its words where there is
 * room, as an icon where there is less; on a phone the main one, and the others in a menu.
 */
function BarActions({
  actions,
  slots,
}: {
  actions: PageAction[];
  slots: readonly HTMLElement[];
}) {
  const wide = useMinWidth(640);
  // the width from which a conversation's items in this bar have their words
  const named = useMinWidth(1000);
  const main =
    actions.find((a) => a.emphasis) ??
    actions.find((a) => a.primary) ??
    actions[0]!;
  const stand = wide ? actions.slice(0, slots.length) : [main];
  const rest = wide ? [] : actions.filter((a) => a !== main && a.onSelect);
  const items = stand.map(
    (a) =>
      a.node ?? (
        <ToolbarItem
          icon={a.icon}
          label={String(a.label)}
          showLabel={named}
          emphasis={a.emphasis}
          disabled={a.disabled}
          onClick={a.onSelect}
        />
      ),
  );
  if (rest.length)
    items.push(
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <ToolbarItem
            icon={<MoreHorizontal />}
            label={t("shell.page.moreActions")}
          />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          {rest.map((a) => (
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
      </DropdownMenu>,
    );
  return items.map((item, i) => slots[i] && createPortal(item, slots[i]));
}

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
  if (slot !== undefined)
    return (
      <>
        <h1 className="sr-only">{title}</h1>
        {slot && actions.length > 0 && (
          <BarActions actions={actions} slots={slot} />
        )}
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
