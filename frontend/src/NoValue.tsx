import type { ReactNode } from "react";

/** A stat tile's value slot when nothing is measured: words, never a dash; the same muted style on every tile. */
export function NoValue({
  children,
  testId,
}: {
  children: ReactNode;
  testId?: string;
}) {
  return (
    <span
      className="text-base font-semibold text-muted-foreground"
      data-testid={testId}
    >
      {children}
    </span>
  );
}
