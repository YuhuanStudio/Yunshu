/** The value of one key of a front matter block, a folded value on the lines under it included. */
function valueOf(lines: string[], key: string) {
  const at = lines.findIndex((l) => l.startsWith(`${key}:`));
  if (at < 0) return "";
  let value = lines[at]!.slice(key.length + 1).trim();
  if (!value || /^[>|][+-]?$/.test(value)) {
    const next = lines.slice(at + 1);
    const end = next.findIndex((l) => l.trim() && !/^\s/.test(l));
    value = next
      .slice(0, end < 0 ? next.length : end)
      .map((l) => l.trim())
      .join(" ");
  } else value = value.replace(/^(["'])(.*)\1$/, "$2");
  return value.replace(/\s+/g, " ").trim();
}

/** A whole SKILL.md (front matter, then the steps), or `null` when the text is not one. */
export function readSkillText(text: string) {
  const found =
    /^---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n([\s\S]*))?$/.exec(
      text.trim(),
    );
  if (!found) return null;
  const lines = found[1]!.split(/\r?\n/);
  const name = valueOf(lines, "name");
  const description = valueOf(lines, "description");
  return name || description
    ? { name, description, body: (found[2] ?? "").trim() }
    : null;
}
