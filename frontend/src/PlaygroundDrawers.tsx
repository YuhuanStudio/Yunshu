import type { ReactNode } from "react";
import { Dialog, DialogContent, DialogTitle, Sheet } from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";

/** The settings panel off the wide layout. */
export function PlaygroundSettingsSheet({
  open,
  onClose,
  children,
}: {
  open: boolean;
  onClose: () => void;
  children: ReactNode;
}) {
  return (
    <Sheet
      open={open}
      onClose={onClose}
      title={t("playground.composer.params")}
      closeLabel={t("playground.params.close")}
    >
      <div className="-m-3">{children}</div>
    </Sheet>
  );
}

/** A sent picture at full size. */
export function PlaygroundPicture({
  picture,
  onClose,
}: {
  picture: { name: string; url: string } | null;
  onClose: () => void;
}) {
  return (
    <Dialog open={!!picture} onOpenChange={(o) => !o && onClose()}>
      <DialogContent closeLabel={t("playground.params.close")}>
        <DialogTitle className="truncate text-sm">{picture?.name}</DialogTitle>
        {picture && (
          <img
            src={picture.url}
            alt={picture.name}
            className="max-h-[70vh] w-full object-contain"
          />
        )}
      </DialogContent>
    </Dialog>
  );
}
