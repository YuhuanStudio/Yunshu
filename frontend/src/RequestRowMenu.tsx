import {
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@yuhuanowo/yunui";
import { Hourglass, MoreHorizontal, Play, X } from "lucide-react";
import { t } from "./i18n/index.ts";

/** The "..." menu of a request row in flight: whether it can wait, and cancel. Cancel lives here, not as a button beside Details. */
export default function RequestRowMenu({
  disabled,
  waits,
  onWaits,
  onCancel,
}: {
  disabled: boolean;
  /** The request can wait; undefined: this engine does not say. */
  waits?: boolean;
  onWaits: (waits: boolean) => void;
  onCancel: () => void;
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          variant="ghost"
          size="icon"
          className="shrink-0 h-7 w-7"
          aria-label={t("requests.list.moreActions")}
        >
          <MoreHorizontal size={16} />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        {waits !== undefined && (
          <DropdownMenuItem
            disabled={disabled}
            onSelect={() => onWaits(!waits)}
            data-testid="request-can-wait"
          >
            {waits ? <Play size={14} /> : <Hourglass size={14} />}
            {t(waits ? "requests.list.setNormal" : "requests.list.setCanWait")}
          </DropdownMenuItem>
        )}
        <DropdownMenuItem
          disabled={disabled}
          className="text-error"
          onSelect={onCancel}
        >
          <X size={14} />
          {t("requests.list.cancel")}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
