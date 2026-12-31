import {
  Button,
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  Field,
  IconButton,
  PaletteSwatches,
} from "@yuhuanowo/yunui";
import { t, tr } from "./i18n/index.ts";
import { GroupFace } from "./GroupFace.tsx";
import { GROUP_ICONS } from "./group-icons.ts";
import { MEMBER_COLORS, type Group } from "./group-store.ts";

/** Choose the group's mark: its members', or an icon in a colour. Each choice is kept at once. */
export default function GroupIconDialog({
  group,
  onChange,
  onClose,
}: {
  group: Group;
  onChange: (change: Pick<Group, "icon" | "color" | "picture">) => void;
  onClose: () => void;
}) {
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        aria-describedby={undefined}
        closeLabel={t("groups.close")}
        data-testid="group-icon-dialog"
      >
        <DialogHeader>
          <DialogTitle>{t("groups.icon.title")}</DialogTitle>
        </DialogHeader>
        <div className="flex flex-col gap-3">
          <div className="self-center">
            <GroupFace group={group} size={64} />
          </div>
          <Field label={t("groups.icon.pick")}>
            <div className="flex flex-wrap items-center gap-1">
              <Button
                size="sm"
                variant={group.icon || group.picture ? "outline" : "secondary"}
                aria-pressed={!group.icon && !group.picture}
                onClick={() =>
                  onChange({ icon: undefined, picture: undefined })
                }
              >
                {t("groups.icon.members")}
              </Button>
              {Object.entries(GROUP_ICONS).map(([id, Icon]) => (
                <IconButton
                  key={id}
                  size="sm"
                  // i18n-keys: groups.icon.
                  label={tr(`groups.icon.${id}`)}
                  pressed={group.icon === id}
                  icon={<Icon size={16} />}
                  onClick={() => onChange({ icon: id, picture: undefined })}
                />
              ))}
            </div>
          </Field>
          {group.icon && (
            <PaletteSwatches
              label={t("groups.icon.color")}
              size="sm"
              palettes={MEMBER_COLORS}
              value={group.color ?? "blue"}
              onChange={(color) => onChange({ color })}
            />
          )}
        </div>
        <DialogFooter>
          <Button size="sm" onClick={onClose}>
            {t("groups.icon.done")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
