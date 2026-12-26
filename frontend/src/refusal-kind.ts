/** Why the server refused, as far as its own words say. */
export type RefusalKind =
  | "unknown"
  | "scope"
  | "disabled"
  | "expired"
  | "locked"
  | "throttled"
  | "origin"
  | "noauth"
  | "other";

/** The sentences of `yunshu_gateway` (tests/unit/test_admin_key_flow.py keeps them in step). */
const REASONS: [RegExp, RefusalKind][] = [
  [/Too many failed authentication/, "throttled"],
  [/No authentication configured/, "noauth"],
  [/was not served from the address/, "origin"],
  [/lacks the 'admin' scope|needs the admin scope/, "scope"],
  [/This API key is disabled/, "disabled"],
  [/This API key has expired/, "expired"],
  [/API key file cannot be read/, "locked"],
  [/Invalid or missing|Missing or invalid/, "unknown"],
];

export function refusalKind(status: unknown, text: string): RefusalKind {
  const found = REASONS.find(([pattern]) => pattern.test(text))?.[1];
  return status === 429 ? "throttled" : (found ?? "other");
}
