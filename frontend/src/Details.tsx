import { useState, type ReactNode } from "react";
import { Button } from "@yuhuanowo/yunui";
import { ChevronDown } from "lucide-react";

/** Text that is there for who asks: one small label that opens it, in place of the browser's own triangle. */
export function Details({
  label,
  className = "",
  children,
}: {
  label: string;
  className?: string;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <div className={`text-xs text-muted-foreground ${className}`}>
      <Button
        variant="link"
        className="h-auto gap-1 bg-none! p-0 text-xs text-muted-foreground"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        {label}
        <ChevronDown
          size={12}
          className={`transition-transform ${open ? "rotate-180" : ""}`}
        />
      </Button>
      <div hidden={!open}>{children}</div>
    </div>
  );
}
