import { modelLabel } from "./ui";
import { Checkbox, IconButton } from "@yuhuanowo/yunui";
import { Pin } from "lucide-react";
import { t } from "./i18n/index.ts";

/** Pin to the top of the library and tick for comparison: the two things a person does with a row before acting on it. */
export function ModelRowTools({
  id,
  pinned,
  selected,
  onPin,
  onSelect,
}: {
  id: string;
  pinned: boolean;
  selected: boolean;
  onPin: (id: string) => void;
  onSelect: (id: string) => void;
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
        aria-label={t("models.table.selectRow", { name: modelLabel(id) })}
        data-testid="model-tick"
        checked={selected}
        onCheckedChange={() => onSelect(id)}
      />
    </div>
  );
}
