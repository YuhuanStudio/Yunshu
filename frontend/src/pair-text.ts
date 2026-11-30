/**
 * One rule for every "x / y" the console shows (a value / limit, done / total, used / total): nothing on either side is a single dash,
 * the console's empty-cell convention; one side missing keeps the slash with a dash on that side ("— / 12", "3 / —"). A value counts as
 * missing when it is null, undefined, a non-finite number, or the text an earlier formatter already made of a missing value ("", "-", "—").
 */
export const EMPTY = "—";

export const isEmptyValue = (v: unknown): boolean =>
  v == null ||
  v === "" ||
  v === "-" ||
  v === EMPTY ||
  (typeof v === "number" && !Number.isFinite(v));

/** `a / b`, or a single dash when both are missing. */
export function pairText(
  a: string | number | null | undefined,
  b: string | number | null | undefined,
  separator = " / ",
): string {
  const ea = isEmptyValue(a),
    eb = isEmptyValue(b);
  if (ea && eb) return EMPTY;
  return `${ea ? EMPTY : a}${separator}${eb ? EMPTY : b}`;
}

/** A translated sentence that holds the pair ("命中 {cached} / {prompt}"): a single dash when both are missing, a dash for the missing one. */
export function pairOf(
  render: (a: string, b: string) => string,
  a: string | number | null | undefined,
  b: string | number | null | undefined,
): string {
  const ea = isEmptyValue(a),
    eb = isEmptyValue(b);
  if (ea && eb) return EMPTY;
  return render(ea ? EMPTY : String(a), eb ? EMPTY : String(b));
}
