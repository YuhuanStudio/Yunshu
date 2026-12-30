/** Lists kept in this browser are read back only when every entry has the text fields it needs. */
export const listOf =
  <T>(...fields: (keyof T & string)[]) =>
  (value: unknown): value is T[] =>
    Array.isArray(value) &&
    value.every(
      (x) =>
        !!x &&
        typeof x === "object" &&
        fields.every(
          (f) => typeof (x as Record<string, unknown>)[f] === "string",
        ),
    );
