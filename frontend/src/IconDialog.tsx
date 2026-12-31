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
import type { ReactNode } from "react";
import { t, tr } from "./i18n/index.ts";
import type { Mark } from "./ChosenMark.tsx";
import { GROUP_ICONS } from "./group-icons.ts";
import { MEMBER_COLORS } from "./group-store.ts";

/** Choose the mark of a group or a server: its own (a group's members, a server's service), or an icon in a colour.
 *  Each choice is kept at once. */
export default function IconDialog({
  title,
  own,
  face,
  mark,
  testId,
  onChange,
  onUpload,
  onClose,
}: {
  title: string;
  /** What it is called when nothing is chosen. */
  own: string;
  face: ReactNode;
  mark: Mark;
  testId: string;
  onChange: (change: Mark) => void;
  /** Offers a picture of one's own here. */
  onUpload?: () => void;
  onClose: () => void;
}) {
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        aria-describedby={undefined}
        closeLabel={t("groups.close")}
        data-testid={testId}
      >
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
        </DialogHeader>
        <div className="flex flex-col gap-3">
          <div className="self-center">{face}</div>
          <Field label={t("groups.icon.pick")}>
            <div className="flex flex-wrap items-center gap-1">
              <Button
                size="sm"
                variant={mark.icon || mark.picture ? "outline" : "secondary"}
                aria-pressed={!mark.icon && !mark.picture}
                onClick={() =>
                  onChange({ icon: undefined, picture: undefined })
                }
              >
                {own}
              </Button>
              {Object.entries(GROUP_ICONS).map(([id, Icon]) => (
                <IconButton
                  key={id}
                  size="sm"
                  // i18n-keys: groups.icon.
                  label={tr(`groups.icon.${id}`)}
                  pressed={mark.icon === id}
                  icon={<Icon size={16} />}
                  onClick={() => onChange({ icon: id, picture: undefined })}
                />
              ))}
            </div>
          </Field>
          {mark.icon && (
            <PaletteSwatches
              label={t("groups.icon.color")}
              size="sm"
              palettes={MEMBER_COLORS}
              value={mark.color ?? "blue"}
              onChange={(color) => onChange({ color })}
            />
          )}
        </div>
        <DialogFooter>
          {onUpload && (
            <Button size="sm" variant="outline" onClick={onUpload}>
              {t("groups.icon.upload")}
            </Button>
          )}
          <Button size="sm" onClick={onClose}>
            {t("groups.icon.done")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
