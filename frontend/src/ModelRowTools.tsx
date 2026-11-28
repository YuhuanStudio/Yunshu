import { Checkbox, IconButton } from "@yuhuanowo/yunui";
import { Pin } from "lucide-react";
import { t } from "./i18n/index.ts";

/** Pin to the top of the library and tick for comparison: the two things a person does with a row before acting on it. */
export function ModelRowTools({
  id,
  pinned,
  compared,
  onPin,
  onCompare,
}: {
  id: string;
  pinned: boolean;
  compared: boolean;
  onPin: (id: string) => void;
  onCompare: (id: string) => void;
}) {
  return (
    <div
      className="flex shrink-0 items-center gap-1"
      data-testid="model-row-tools"
      data-model-id={id}
    >
      <IconButton
        type="button"
        label={pinned ? t("models.list.unpin") : t("models.list.pin")}
        aria-pressed={pinned}
        data-testid="model-pin"
        className={pinned ? "text-foreground" : "text-muted-foreground"}
        icon={<Pin size={14} fill={pinned ? "currentColor" : "none"} />}
        onClick={() => onPin(id)}
      />
      <Checkbox
        aria-label={
          compared
            ? t("models.list.compare.unpick")
            : t("models.list.compare.pick")
        }
        data-testid="model-compare-tick"
        checked={compared}
        onCheckedChange={() => onCompare(id)}
      />
    </div>
  );
}
