import { File, FileText, Link, type LucideIcon } from "lucide-react";

const GLYPH: Record<"doc" | "file" | "link", LucideIcon> = {
  doc: FileText,
  file: File,
  link: Link,
};

/**
 * A file as the square tile a picture is, for YunUI's ChatAttachment: its glyph and its name, the ending always readable.
 * What there is to say besides (its size, how it is sent) is the tile's tooltip.
 */
export function fileTile(
  name: string,
  {
    kind = "doc",
    note,
  }: { kind?: "doc" | "file" | "link"; note?: string } = {},
) {
  const Glyph = GLYPH[kind];
  const dot = kind === "link" ? -1 : name.lastIndexOf(".");
  const cut = dot > 0 && name.length - dot <= 6 ? dot : name.length;
  return {
    size: "lg" as const,
    title: note ? `${name}\n${note}` : name,
    meta: note,
    preview: (
      <span className="flex size-full min-w-0 flex-col items-center justify-center gap-1 px-1.5">
        <Glyph size={18} aria-hidden />
        <span
          aria-hidden
          className="flex w-full justify-center text-2xs leading-4 text-foreground"
        >
          <span className="truncate">{name.slice(0, cut)}</span>
          <span className="shrink-0">{name.slice(cut)}</span>
        </span>
      </span>
    ),
  };
}

/** A picture as such a tile. */
export const pictureTile = (name: string, src: string) => ({
  size: "lg" as const,
  preview: <img src={src} alt={name} className="size-full object-cover" />,
});
