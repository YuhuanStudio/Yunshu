import { splitBytes } from "./byte-format.ts";

/** A byte count, `3.3 GB`: the unit small and muted after one space. */
export function ByteValue({
  bytes,
  className = "",
}: {
  bytes: number | null | undefined;
  className?: string;
}) {
  const { value, unit } = splitBytes(bytes);
  return (
    <span className={`tabular-nums ${className}`}>
      {value}
      {unit && (
        <span className="text-xs font-normal text-muted-foreground">
          {" "}
          {unit}
        </span>
      )}
    </span>
  );
}
