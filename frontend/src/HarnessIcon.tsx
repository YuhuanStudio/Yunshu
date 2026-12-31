import { Suspense } from "react";
import { lazyPart } from "./lazy-page";

const LocalProviderIcon = lazyPart(() => import("./LocalProviderIcon"));
const MARK: Record<string, string> = { claude: "claudecode" };

/** The mark of a coding agent, by the name the console knows it under. */
export default function HarnessIcon({
  id,
  size = 20,
}: {
  id: string;
  size?: number;
}) {
  return (
    <span
      aria-hidden="true"
      className="inline-flex shrink-0 items-center justify-center"
      style={{ width: size, height: size }}
    >
      <Suspense fallback={null}>
        <LocalProviderIcon id={MARK[id] ?? id} size={size} />
      </Suspense>
    </span>
  );
}
