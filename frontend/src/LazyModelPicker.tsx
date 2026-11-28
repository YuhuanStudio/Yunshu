import { lazy, Suspense, type ComponentProps } from "react";

/**
 * The model pickers pull in YunUI's popover and picker code: not needed to paint a page, only to open one. A page
 * whose first paint should not wait for them (the overview, requests) uses these; the slot keeps the trigger's
 * height until the code arrives.
 */
const Single = lazy(() =>
  import("./ModelPicker").then((m) => ({ default: m.ModelPicker })),
);
const Multi = lazy(() =>
  import("./ModelPicker").then((m) => ({ default: m.ModelMultiPicker })),
);

const slot = (className?: string) => (
  <div aria-hidden="true" className={`h-9 ${className ?? ""}`} />
);

export function ModelPicker(props: ComponentProps<typeof Single>) {
  return (
    <Suspense fallback={slot(props.className)}>
      <Single {...props} />
    </Suspense>
  );
}

export function ModelMultiPicker(props: ComponentProps<typeof Multi>) {
  return (
    <Suspense fallback={slot(props.className)}>
      <Multi {...props} />
    </Suspense>
  );
}
