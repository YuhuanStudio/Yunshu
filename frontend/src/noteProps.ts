/** A note's own named values, and the front matter lines they become in a .md file. */

export const PROPERTY_TYPES = [
  "text",
  "number",
  "date",
  "checkbox",
  "list",
] as const;
export type PropertyType = (typeof PROPERTY_TYPES)[number];

export type NoteProperty = { id: string; name: string } & (
  | { type: "text" | "number" | "date"; value: string }
  | { type: "checkbox"; value: boolean }
  | { type: "list"; value: string[] }
);

const isProperty = (v: unknown): v is NoteProperty => {
  if (typeof v !== "object" || v === null) return false;
  const p = v as Record<string, unknown>;
  if (typeof p.id !== "string" || typeof p.name !== "string") return false;
  if (p.type === "checkbox") return typeof p.value === "boolean";
  if (p.type === "list")
    return (
      Array.isArray(p.value) && p.value.every((x) => typeof x === "string")
    );
  return (
    (p.type === "text" || p.type === "number" || p.type === "date") &&
    typeof p.value === "string"
  );
};

/** Notes stored before properties have none; a damaged entry is left out, never the note. */
export const propsOf = (note: { properties?: unknown }): NoteProperty[] =>
  Array.isArray(note.properties) ? note.properties.filter(isProperty) : [];

const NUMBER = /^-?(0|[1-9]\d*)(\.\d+)?$/;
const DATE = /^\d{4}-\d{2}-\d{2}$/;

export const splitList = (text: string) =>
  text
    .split(/[,，、]/)
    .map((x) => x.trim())
    .filter(Boolean);

const asText = (p: NoteProperty) =>
  p.type === "list" ? p.value.join(", ") : String(p.value);

/** The same property as another type, keeping what of its value still means something. */
export function asType(p: NoteProperty, type: PropertyType): NoteProperty {
  const { id, name } = p;
  const text = p.type === "checkbox" && !p.value ? "" : asText(p).trim();
  if (type === "checkbox")
    return { id, name, type, value: /^(true|yes|1)$/i.test(text) };
  if (type === "list") return { id, name, type, value: splitList(text) };
  if (type === "number")
    return { id, name, type, value: NUMBER.test(text) ? text : "" };
  if (type === "date")
    return { id, name, type, value: DATE.test(text) ? text : "" };
  return { id, name, type, value: text };
}

/** YAML reads a JSON string as the same string, so quote whenever a bare word could mean something else. */
const scalar = (text: string) =>
  /^[\p{L}_][\p{L}\p{N}_ ./-]*$/u.test(text) &&
  !text.endsWith(" ") &&
  !/^(true|false|null|yes|no|on|off)$/i.test(text)
    ? text
    : JSON.stringify(text);

export function propertyLines(properties: readonly NoteProperty[]): string[] {
  return properties
    .filter((p) => p.name.trim())
    .map((p) => {
      const value =
        p.type === "checkbox"
          ? String(p.value)
          : p.type === "list"
            ? `[${p.value.map((x) => JSON.stringify(x)).join(", ")}]`
            : p.type === "number" || p.type === "date"
              ? p.value
              : scalar(p.value);
      return `${scalar(p.name.trim())}: ${value}`.trimEnd();
    });
}

function unquote(text: string): string {
  if (text.startsWith('"')) {
    try {
      const value: unknown = JSON.parse(text);
      if (typeof value === "string") return value;
    } catch {
      return text;
    }
  }
  const single = /^'(.*)'$/.exec(text);
  return single ? single[1]!.replace(/''/g, "'") : text;
}

/** The items of `[a, "b, c"]`. */
const items = (inner: string) =>
  (inner.match(/"(?:\\.|[^"\\])*"|'(?:''|[^'])*'|[^,]+/g) ?? [])
    .map((x) => unquote(x.trim()))
    .filter(Boolean);

/** One `name: value` line, or null when it is YAML this does not read. */
export function readProperty(line: string, id: string): NoteProperty | null {
  const m = /^("(?:\\.|[^"\\])*"|[^\s:#[{"'-][^:]*):(?:[ \t]+(.*))?$/.exec(
    line.trimEnd(),
  );
  if (!m) return null;
  const name = unquote(m[1]!).trim();
  const raw = (m[2] ?? "").trim();
  if (!name || /^[|>&*{]/.test(raw)) return null;
  if (raw === "true" || raw === "false")
    return { id, name, type: "checkbox", value: raw === "true" };
  const list = /^\[(.*)\]$/.exec(raw);
  if (list) return { id, name, type: "list", value: items(list[1]!) };
  if (NUMBER.test(raw)) return { id, name, type: "number", value: raw };
  if (DATE.test(raw)) return { id, name, type: "date", value: raw };
  return { id, name, type: "text", value: unquote(raw) };
}
