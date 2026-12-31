import { lazyPart } from "./lazy-page";
import { memo, Suspense, type ComponentProps } from "react";

// The highlighter (shiki core, ~57 KB gzip) loads only when a code block is shown,
// not with every route that merely contains one.
const CodeBlockImpl = lazyPart(() =>
  import("@yuhuanowo/yunui/code").then((m) => ({ default: m.CodeBlock })),
);
type Props = ComponentProps<typeof CodeBlockImpl>;

/**
 * Drawn again only when what it is given changes. YunUI's block empties and refills its code on every redraw; on a page
 * that follows the engine that is every second, and Safari, seeing the page shorter for a moment, pulls a reader at the
 * end of it back up.
 */
export const CodeBlock = memo(function CodeBlock(props: Props) {
  return (
    <Suspense
      fallback={
        <pre
          className={`overflow-x-auto rounded-lg border border-border bg-(--bg-elevated) p-3 font-mono text-xs ${props.className ?? ""}`}
        >
          {props.children}
        </pre>
      }
    >
      <CodeBlockImpl {...props} />
    </Suspense>
  );
});
