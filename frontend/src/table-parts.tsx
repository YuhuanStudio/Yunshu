import { Fragment, type ReactNode } from "react";

/**
 * The one table composition of the console (the Yunxin model-page tables, same YunUI): auto layout where the entity
 * column takes the slack (`w-full`), tighter 12 px cell padding, numbers right-aligned in mono tabular figures, and a
 * secondary value never adds height. Spread `TABLE_CLASS` on every `<Table>`.
 */
export const TABLE_CLASS = "[&_th]:px-3 [&_td]:px-3";
/** The entity column: takes the slack but never pushes the table wider, so the name truncates on a phone. */
export const ENTITY_CELL = "w-full max-w-0";
/** A numeric cell: right-aligned mono figures that never wrap. */
export const NUM_CELL = "text-right font-mono tabular-nums whitespace-nowrap";

/**
 * A primary figure with a secondary line that hangs under it (absolute, 10 px muted) instead of adding a second
 * in-flow line, so every row's main figures share one centre line whichever cells carry a sub-label.
 */
export function Hanging({
  children,
  under,
  align = "end",
}: {
  children: ReactNode;
  under?: ReactNode;
  align?: "end" | "start";
}) {
  return (
    <div
      className={`relative flex flex-col ${align === "end" ? "items-end" : "items-start"}`}
    >
      <span>{children}</span>
      {under != null && (
        <span
          className={`absolute top-full mt-0.5 text-[10px] text-muted-foreground ${align === "end" ? "right-0" : "left-0"}`}
        >
          {under}
        </span>
      )}
    </div>
  );
}

/** A 28 px rounded tile that carries a glyph in the entity cell (the Yunxin provider icon slot). */
export function EntityIcon({ children }: { children: ReactNode }) {
  return (
    <span
      aria-hidden="true"
      className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-muted text-muted-foreground"
    >
      {children}
    </span>
  );
}

/** A name that may wrap: it breaks after a slash, underscore or hyphen first (org/ running-one), mid-word only when nothing else fits. */
export function breakable(text: string) {
  return text.split(/([/_-])/).map((part, i) =>
    i % 2 ? (
      <Fragment key={i}>
        {part}
        <wbr />
      </Fragment>
    ) : (
      part
    ),
  );
}

/**
 * The entity cell: icon, then a name line (`font-medium truncate` plus shrink-0 badges) and an optional id line
 * under it. Pass `id` as a node (an IDBadge) so it keeps its own truncation.
 */
export function Entity({
  icon,
  name,
  badges,
  id,
  title,
}: {
  icon?: ReactNode;
  name: ReactNode;
  badges?: ReactNode;
  id?: ReactNode;
  title?: string;
}) {
  return (
    <div className="flex items-center gap-2.5" title={title}>
      {icon}
      <div className="min-w-0">
        <div
          data-entity-row=""
          className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-0.5"
        >
          <span data-entity-name="" className="min-w-0 break-words font-medium">
            {typeof name === "string" ? breakable(name) : name}
          </span>
          {badges}
        </div>
        {id != null && <div className="mt-0.5 max-w-[16rem]">{id}</div>}
      </div>
    </div>
  );
}
