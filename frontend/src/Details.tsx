import type { ReactNode } from "react";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@yuhuanowo/yunui";

/** Text that is there for who asks: one small label that opens it. */
export function Details({
  label,
  className = "",
  children,
}: {
  label: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <Collapsible className={className}>
      <CollapsibleTrigger variant="line">{label}</CollapsibleTrigger>
      {/* kept in the page while folded: controls and counts inside go on working */}
      <CollapsibleContent forceMount className="data-[state=closed]:hidden">
        <div className="text-xs text-muted-foreground">{children}</div>
      </CollapsibleContent>
    </Collapsible>
  );
}
