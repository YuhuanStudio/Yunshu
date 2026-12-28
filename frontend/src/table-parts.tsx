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
