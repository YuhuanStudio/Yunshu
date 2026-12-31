import { loadModelMessages } from "./i18n/index.ts";
import { lazyPart } from "./lazy-page";
import { Suspense, type ComponentProps } from "react";

/**
 * The model pickers pull in YunUI's popover and picker code: not needed to paint a page, only to open one. A page
 * whose first paint should not wait for them (the overview, requests) uses these; the slot keeps the trigger's
 * height until the code arrives.
 */
const pickers = async () =>
  (await Promise.all([import("./ModelPicker"), loadModelMessages()]))[0];
const Single = lazyPart(() =>
  pickers().then((m) => ({ default: m.ModelPicker })),
);
const Multi = lazyPart(() =>
  pickers().then((m) => ({ default: m.ModelMultiPicker })),
);

/** A trigger is 20 px of content (the icon) plus 16 px of padding and the 2 px border (YunUI's picker trigger). */
const slot = (
  className?: string,
  size: "compact" | "single" | "multi" = "single",
) => (
  <div
    aria-hidden="true"
    className={`${size === "multi" ? "h-[2.875rem]" : size === "compact" ? "h-8" : "h-[2.375rem]"} ${className ?? ""}`}
  />
);

/** `compact`: the page sizes the trigger to 32 px, so the slot holds that. */
export function ModelPicker({
  compact,
  ...props
}: ComponentProps<typeof Single> & { compact?: boolean }) {
  return (
    <Suspense fallback={slot(props.className, compact ? "compact" : "single")}>
      <Single {...props} />
    </Suspense>
  );
}

/** `compact`: the page sizes the trigger to 32 px (a toolbar), so the slot holds that. */
export function ModelMultiPicker({
  compact,
  ...props
}: ComponentProps<typeof Multi> & { compact?: boolean }) {
  return (
    <Suspense fallback={slot(props.className, compact ? "compact" : "multi")}>
      <Multi {...props} />
    </Suspense>
  );
}
