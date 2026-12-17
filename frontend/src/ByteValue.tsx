import { UnitValue } from "@yuhuanowo/yunui";
import { splitBytes } from "./byte-format.ts";

/** A byte count, `3.3 GB`: maps the bytes to YunUI's UnitValue (figure, then the unit small and muted). */
export function ByteValue({
  bytes,
  className = "",
}: {
  bytes: number | null | undefined;
  className?: string;
}) {
  const { value, unit } = splitBytes(bytes);
  return <UnitValue value={value} unit={unit} className={className} />;
}
