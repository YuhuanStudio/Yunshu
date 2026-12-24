import type { ReactNode } from "react";
import {
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@yuhuanowo/yunui";
import { MoreHorizontal } from "lucide-react";
import { t } from "./i18n/index.ts";

export type RowMenuItem = {
  label: string;
  onSelect: () => void;
  danger?: boolean;
};

/** One saved thing of the Playground (a preset, a conversation): its name, one line about it, the one thing to do with it, the rest in a menu. */
export function LibraryRow({
  title,
  meta,
  action,
  onAction,
  menu = [],
  children,
  ...props
}: {
  title: ReactNode;
  meta: ReactNode;
  action: string;
  onAction: () => void;
  menu?: RowMenuItem[];
  /** An editor opened under the row. */
  children?: ReactNode;
  "data-testid"?: string;
}) {
  return (
    <li className="py-2" {...props}>
      <div className="flex items-center gap-1">
        <div className="min-w-0 flex-1">
          <span className="block truncate text-sm font-medium">{title}</span>
          <span className="block truncate text-xs tabular-nums text-muted-foreground">
            {meta}
          </span>
        </div>
        <Button size="sm" variant="ghost" onClick={onAction}>
          {action}
        </Button>
        {menu.length > 0 && (
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button
                variant="ghost"
                size="icon"
                className="h-8 w-8"
                aria-label={t("requests.list.moreActions")}
              >
                <MoreHorizontal size={16} />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              {menu.map((m) => (
                <DropdownMenuItem
                  key={m.label}
                  className={m.danger ? "text-error" : undefined}
                  onSelect={m.onSelect}
                >
                  {m.label}
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        )}
      </div>
      {children}
    </li>
  );
}
