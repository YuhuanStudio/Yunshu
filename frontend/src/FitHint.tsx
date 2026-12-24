import type { fitVerdict } from "./memory-api";

/** Memory in words only where it matters: a model that may not fit, or only just. One that fits says nothing. */
export function FitHint({
  fit,
  className = "",
}: {
  fit: ReturnType<typeof fitVerdict> | null;
  className?: string;
}) {
  if (fit?.verdict !== "no" && fit?.verdict !== "tight") return null;
  return (
    <p
      data-testid="fit-hint"
      data-verdict={fit.verdict}
      className={`text-xs ${fit.verdict === "no" ? "text-error" : "text-muted-foreground"} ${className}`}
    >
      {fit.text}
    </p>
  );
}
