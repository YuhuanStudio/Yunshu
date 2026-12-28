import { IconTile } from "@yuhuanowo/yunui";
import { CircleHelp, type LucideIcon } from "lucide-react";

/** A neutral tile with one glyph, in the size box of a model's icon (YunUI IconTile). */
export function GlyphTile({
  glyph: Glyph,
  size,
}: {
  glyph: LucideIcon;
  size: number;
}) {
  return (
    <IconTile size={size} data-icon-slot="" aria-hidden="true">
      <Glyph strokeWidth={1.75} />
    </IconTile>
  );
}

/** The icon box of a request whose model the engine did not report: the same box as every model's icon. Apart from
 *  LocalModelIcon, so a list does not load the icon registry for it. */
export function UnknownModelIcon({ size = 28 }: { size?: number }) {
  return <GlyphTile glyph={CircleHelp} size={size} />;
}
