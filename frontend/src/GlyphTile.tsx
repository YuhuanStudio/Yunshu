import { CircleHelp, type LucideIcon } from "lucide-react";

/** A neutral tile with one glyph, in the size box of a model's icon. */
export function GlyphTile({
  glyph: Glyph,
  size,
}: {
  glyph: LucideIcon;
  size: number;
}) {
  return (
    <span
      data-icon-slot=""
      aria-hidden="true"
      className="inline-flex shrink-0 items-center justify-center rounded-lg border border-border bg-muted text-muted-foreground"
      style={{ width: size, height: size }}
    >
      <Glyph size={Math.round(size * 0.5)} strokeWidth={1.75} />
    </span>
  );
}

/** The icon box of a request whose model the engine did not report: the same box as every model's icon. Apart from
 *  LocalModelIcon, so a list does not load the icon registry for it. */
export function UnknownModelIcon({ size = 28 }: { size?: number }) {
  return <GlyphTile glyph={CircleHelp} size={size} />;
}
