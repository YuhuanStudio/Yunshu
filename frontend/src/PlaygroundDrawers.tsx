import type { ReactNode } from "react";
import { Sheet } from "@yuhuanowo/yunui";
import { ImageLightbox } from "@yuhuanowo/yunui/content";
import { t } from "./i18n/index.ts";
import type { Attached } from "./chat/attached.ts";
import type { GeneratedImage } from "./chat/generated-image.ts";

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

type Picture = { name: string; url: string };

/** A picture at full size; one of the conversation steps through all of them. */
export function PlaygroundPicture({
  messages = [],
  picture,
  onAt,
  onClose,
}: {
  messages?: readonly {
    files?: readonly Attached[];
    images?: readonly GeneratedImage[];
  }[];
  picture: Picture;
  onAt?: (picture: Attached) => void;
  onClose: () => void;
}) {
  const all = new Map<string, Picture>();
  for (const m of messages) {
    for (const f of m.files ?? []) if (f.kind === "image") all.set(f.url, f);
    for (const i of m.images ?? [])
      if (i.url) all.set(i.url, { name: i.prompt ?? "", url: i.url });
  }
  // one still in the composer is not part of the conversation yet: it is shown alone
  const list = all.has(picture.url) ? [...all.values()] : [picture];
  const index = list.findIndex((p) => p.url === picture.url);
  return (
    <ImageLightbox
      isOpen
      items={list.map((p) => ({ src: p.url, alt: p.name, caption: p.name }))}
      index={index}
      onIndexChange={(i) => onAt?.({ kind: "image", ...list[i]! })}
      label={list[index]!.name}
      onClose={onClose}
      download
    />
  );
}
