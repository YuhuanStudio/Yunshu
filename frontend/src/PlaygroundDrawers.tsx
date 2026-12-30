import type { ReactNode } from "react";
import { Sheet } from "@yuhuanowo/yunui";
import { ImageLightbox } from "@yuhuanowo/yunui/content";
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
      {children}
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
    <ImageLightbox
      isOpen={!!picture}
      src={picture?.url ?? ""}
      alt={picture?.name ?? ""}
      caption={picture?.name}
      label={picture?.name}
      onClose={onClose}
      download
    />
  );
}
