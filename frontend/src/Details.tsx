import type { ReactNode } from "react";
import {
  Button,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@yuhuanowo/yunui";
import { ChevronDown } from "lucide-react";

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
    <Collapsible className={`text-xs text-muted-foreground ${className}`}>
      <CollapsibleTrigger asChild>
        <Button
          variant="link"
          className="group h-auto gap-1 bg-none! p-0 text-xs text-muted-foreground"
        >
          {label}
          <ChevronDown
            size={12}
            className="transition-transform group-data-[state=open]:rotate-180"
          />
        </Button>
      </CollapsibleTrigger>
      {/* kept in the page while folded: controls and counts inside go on working */}
      <CollapsibleContent forceMount className="data-[state=closed]:hidden">
        {children}
      </CollapsibleContent>
    </Collapsible>
  );
}
