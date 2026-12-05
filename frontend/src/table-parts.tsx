import { Fragment, type ReactNode } from "react";

import { ENTITY_CELL, NUM_CELL, TABLE_CLASS } from "./table-classes";
export { ENTITY_CELL, NUM_CELL, TABLE_CLASS };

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
 * under it. Pass `id` as a node (an IDBadge) so it keeps its own truncation. `idInline` puts the id on the name line
 * from md up (one line, the name ellipsised first); the id line under the name stays on phones.
 */
export function Entity({
  icon,
  name,
  badges,
  id,
  title,
  idInline = false,
}: {
  icon?: ReactNode;
  name: ReactNode;
  badges?: ReactNode;
  id?: ReactNode;
  title?: string;
  idInline?: boolean;
}) {
  return (
    <div
      // w-0 min-w-full: in a table cell the entity's intrinsic width stays zero, so the column takes what the other
      // columns leave (name + id otherwise made a 372 px cell and a table wider than its card); in a block it is 100%.
      className="flex w-0 min-w-full items-center gap-2.5"
      title={title ?? (typeof name === "string" ? name : undefined)}
    >
      {icon}
      <div className="min-w-0">
        <div data-entity-row="" className="flex min-w-0 items-center gap-x-1.5">
          {/* One line, ellipsis; the full name is in the entity's title. shrink-[100]: the name gives way before the inline id. */}
          <span data-entity-name="" className="min-w-0 shrink-[100] truncate font-medium">
            {name}
          </span>
          {badges}
          {idInline && id != null && (
            <span className="hidden min-w-0 max-w-[9rem] shrink md:inline-flex">
              {id}
            </span>
          )}
        </div>
        {id != null && (
          <div
            className={`mt-0.5 max-w-[16rem] ${idInline ? "md:hidden" : ""}`}
          >
            {id}
          </div>
        )}
      </div>
    </div>
  );
}
