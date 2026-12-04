import {
  Button,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@yuhuanowo/yunui";
import { MoreHorizontal, X } from "lucide-react";
import { t } from "./i18n/index.ts";

/** The "..." menu of a request row in flight: cancel lives here, not as a button beside Details. */
export default function RequestRowMenu({
  disabled,
  onCancel,
}: {
  disabled: boolean;
  onCancel: () => void;
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          variant="ghost"
          size="icon"
          className="h-7 w-7"
          aria-label={t("requests.list.moreActions")}
        >
          <MoreHorizontal size={16} />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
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
