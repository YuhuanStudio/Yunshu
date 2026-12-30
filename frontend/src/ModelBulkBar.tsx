import {
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  IconButton,
} from "@yuhuanowo/yunui";
import { ActionBar } from "@yuhuanowo/yunui/patterns";
import { Ellipsis } from "lucide-react";
import { t } from "./i18n/index.ts";
import type { BulkAction } from "./ModelTable";

/**
 * What can be done with the ticked models: a bar that floats over the end of the page, above the status islands, while
 * there are any. Nothing on the page gives way to it, and it is there however far the list is scrolled.
 */
export function ModelBulkBar({
  ids,
  actions,
  clear,
  all,
  phone,
}: {
  ids: string[];
  actions: BulkAction[];
  clear: () => void;
  /** Ticks every model on the page; absent when they all are. */
  all?: () => void;
  phone: boolean;
}) {
  // a phone has room for the one thing that can be done; the rest is in the menu
  const lead = actions.find((a) => !a.disabled);
  const shown = phone ? (lead ? [lead] : []) : actions;
  const rest = actions.filter((a) => !shown.includes(a));
  return (
    <div
      className="pointer-events-none sticky bottom-0 z-20 flex h-0 items-end justify-center"
      data-testid="model-bulk"
    >
      <ActionBar
        className="pointer-events-auto max-w-full"
        ariaLabel={t("models.table.more")}
        announcement={t("models.table.selected", { n: ids.length })}
        actions={
          <>
            {" "}
            {all && (
              <Button size="sm" variant="ghost" onClick={all}>
                {t("models.table.selectAll")}
              </Button>
            )}
            <Button size="sm" variant="ghost" onClick={clear}>
              {t("models.table.clear")}
            </Button>
            {shown.map((a, i) => (
              <Button
                key={a.id}
                size="sm"
                // as YunUI draws a table's own bar: the first is filled, the rest are quiet
                variant={i === 0 ? "secondary" : "ghost"}
                className={a.destructive ? "text-error" : undefined}
                disabled={a.disabled}
                onClick={() => a.onSelect(ids, clear)}
              >
                {a.icon}
                {a.label}
              </Button>
            ))}
            {rest.length > 0 && (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <IconButton
                    size="sm"
                    label={t("models.table.more")}
                    icon={<Ellipsis />}
                  />
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end">
                  {rest.map((a) => (
                    <DropdownMenuItem
                      key={a.id}
                      disabled={a.disabled}
                      className={a.destructive ? "text-error" : undefined}
                      onSelect={() => a.onSelect(ids, clear)}
                    >
                      {a.icon}
                      {a.label}
                    </DropdownMenuItem>
                  ))}
                </DropdownMenuContent>
              </DropdownMenu>
            )}
          </>
        }
      >
        {t("models.table.selected", { n: ids.length })}
      </ActionBar>
    </div>
  );
}
