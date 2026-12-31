import type { YunUIPalette } from "@yuhuanowo/yunui";
import { groupIcon } from "./group-icons.ts";

/** What a person chose as the face of a group or a server: a picture of their own, or an icon in a colour. */
export interface Mark {
  icon?: string;
  color?: YunUIPalette;
  picture?: string;
}

export function hasMark(mark: Mark | undefined): boolean {
  return !!mark?.picture?.startsWith("data:image/") || !!groupIcon(mark?.icon);
}

/** The chosen face; nothing when none was chosen (`hasMark`). */
export function ChosenMark({
  mark,
  size,
  testId,
}: {
  mark: Mark;
  size: number;
  testId: string;
}) {
  const rounded = size < 28 ? "rounded-md" : "rounded-xl";
  if (mark.picture?.startsWith("data:image/"))
    return (
      <img
        src={mark.picture}
        alt=""
        draggable={false}
        data-testid={`${testId}-picture-face`}
        className={`shrink-0 ${rounded} object-cover`}
        style={{ width: size, height: size }}
      />
    );
  const Icon = groupIcon(mark.icon);
  if (!Icon) return null;
  return (
    <span
      aria-hidden
      data-testid={`${testId}-icon-face`}
      className={`flex shrink-0 items-center justify-center ${rounded} bg-muted-soft`}
      style={{
        width: size,
        height: size,
        color: `var(--scheme-${mark.color ?? "blue"}-600)`,
      }}
    >
      <Icon size={Math.round(size * (size < 28 ? 0.7 : 0.5))} />
    </span>
  );
}
