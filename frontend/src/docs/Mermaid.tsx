import { Suspense } from "react";
import { lazyPage } from "../lazy-page";

const MermaidDiagram = lazyPage(() =>
  import("@yuhuanowo/yunui/content").then((m) => ({
    default: m.MermaidDiagram,
  })),
);

/** A fenced `mermaid` block of the guides, drawn by YunUI; fetched only when a page contains a diagram. */
export function Mermaid({
  chart,
  children,
}: {
  chart?: string;
  children?: string;
}) {
  return (
    <Suspense fallback={<div className="my-6 min-h-40" />}>
      <MermaidDiagram className="my-6" chart={chart ?? children ?? ""} />
    </Suspense>
  );
}
