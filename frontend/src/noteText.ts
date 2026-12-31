/** Reading a note's Markdown: its links, headings, words and the .md file it becomes. */
import { propertyLines, readProperty, type NoteProperty } from "./noteProps.ts";

export interface NoteHeading {
  level: number;
  text: string;
  /** Where its line starts in the body. */
  offset: number;
}

export interface NoteLink {
  title: string;
  heading?: string;
  alias?: string;
}

const LINK = /\[\[([^[\]|#\n]+)(?:#([^[\]|\n]*))?(?:\|([^[\]\n]*))?\]\]/g;
/** Fenced blocks and inline code, where `[[` is only text. */
const CODE = /(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`[^`\n]*`)/;

/** Run `fn` over the parts of the text that are not code. */
function outsideCode(body: string, fn: (part: string) => string): string {
  return body
    .split(CODE)
    .map((part, i) => (i % 2 ? part : fn(part)))
    .join("");
}

export function noteLinks(body: string): NoteLink[] {
  const out: NoteLink[] = [];
  outsideCode(body, (part) => {
    for (const m of part.matchAll(LINK))
      out.push({ title: m[1]!.trim(), heading: m[2], alias: m[3] });
    return part;
  });
  return out;
}

export const NOTE_HREF = "#note-";

const encode = (text: string) =>
  encodeURIComponent(text).replace(/\(/g, "%28").replace(/\)/g, "%29");

/** The note, and the heading in it, that a `#note-` link names. */
export function linkTarget(href: string) {
  const [title = "", heading] = href.slice(NOTE_HREF.length).split("/");
  return {
    title: decodeURIComponent(title),
    heading: heading ? decodeURIComponent(heading) : undefined,
  };
}

/** `[[Title]]` becomes a fragment link the reading view draws itself. */
export const linkNotes = (body: string) =>
  outsideCode(body, (part) =>
    part.replace(
      LINK,
      (_, title: string, heading?: string, alias?: string) =>
        `[${alias?.trim() || (heading ? `${title.trim()} › ${heading}` : title.trim())}](${NOTE_HREF}${encode(title.trim())}${heading?.trim() ? `/${encode(heading.trim())}` : ""})`,
    ),
  );

/** Point every link at `from` to `to`, keeping its heading and shown words. */
export const relink = (body: string, from: string, to: string) =>
  outsideCode(body, (part) =>
    part.replace(
      LINK,
      (all, title: string, heading?: string, alias?: string) =>
        title.trim().toLowerCase() === from.toLowerCase()
          ? `[[${to}${heading === undefined ? "" : `#${heading}`}${alias === undefined ? "" : `|${alias}`}]]`
          : all,
    ),
  );

export function noteHeadings(body: string): NoteHeading[] {
  const out: NoteHeading[] = [];
  let offset = 0;
  let fence = "";
  for (const line of body.split("\n")) {
    const mark = /^\s{0,3}(```|~~~)/.exec(line)?.[1];
    if (mark) fence = fence === "" ? mark : fence === mark ? "" : fence;
    else if (!fence) {
      const m = /^\s{0,3}(#{1,6})\s+(.*?)(?:\s+#+)?\s*$/.exec(line);
      if (m)
        out.push({
          level: m[1]!.length,
          text: m[2]!.replace(LINK, (_, a: string, _h, b) => b || a),
          offset,
        });
    }
    offset += line.length + 1;
  }
  return out;
}

/** Each CJK character is a word; so is each run of letters or digits. */
export const countWords = (body: string) =>
  body.match(
    /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]|(?:(?![\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}])[\p{L}\p{N}])+(?:['’-](?:(?!\p{Script=Han})[\p{L}\p{N}])+)*/gu,
  )?.length ?? 0;

/** Turn the `index`th task box of the text over; code blocks do not count. */
export function toggleTask(body: string, index: number): string {
  let at = 0;
  let fence = "";
  return body
    .split("\n")
    .map((line) => {
      const mark = /^\s{0,3}(```|~~~)/.exec(line)?.[1];
      if (mark) fence = fence === "" ? mark : fence === mark ? "" : fence;
      if (mark || fence) return line;
      return line.replace(
        /^((?:\s*>)*\s*(?:[-*+]|\d+[.)])\s+\[)([ xX])(?=\]\s)/,
        (all, before: string, box: string) =>
          at++ === index ? `${before}${box === " " ? "x" : " "}` : all,
      );
    })
    .join("\n");
}

export function toMarkdownFile(
  tags: readonly string[],
  body: string,
  properties: readonly NoteProperty[] = [],
): string {
  const lines = [
    ...(tags.length ? [`tags: [${tags.join(", ")}]`] : []),
    ...propertyLines(properties),
  ];
  return lines.length ? `---\n${lines.join("\n")}\n---\n\n${body}` : body;
}

/**
 * Take tags and `name: value` lines out of a front matter block. A block holding anything else
 * (nested YAML) keeps those lines in the text.
 */
export function fromMarkdownFile(text: string) {
  const source = text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  const front = /^---\n([\s\S]*?)\n---\n*/.exec(source);
  let tags: string[] = [];
  const properties: NoteProperty[] = [];
  if (!front) return { tags, properties, body: source };
  const lines = front[1]!.split("\n");
  const rest: string[] = [];
  const nested = lines.some((line) => /^(\s|-)/.test(line));
  for (const line of lines) {
    const list = /^tags:[ \t]*\[(.*)\][ \t]*$/.exec(line);
    if (list) {
      tags = list[1]!
        .split(",")
        .map((tag) => tag.trim().replace(/^["'#]+|["']+$/g, ""))
        .filter(Boolean);
      continue;
    }
    const read = nested ? null : readProperty(line, `p${properties.length}`);
    if (read && read.name !== "tags") properties.push(read);
    else rest.push(line);
  }
  const left = rest.join("\n").trim();
  if (!tags.length && !properties.length)
    return { tags, properties, body: source };
  const after = source.slice(front[0].length);
  return {
    tags,
    properties,
    body: left ? `---\n${left}\n---\n\n${after}` : after,
  };
}

/** The line of `body` that names `title` in plain words, not as a link or in code. */
export function mentionLine(body: string, title: string): string | null {
  const want = title.trim().toLowerCase();
  if (!want) return null;
  const plain = body
    .split(CODE)
    .filter((_, i) => i % 2 === 0)
    .join(" ")
    .replace(LINK, " ");
  return (
    plain.split("\n").find((line) => line.toLowerCase().includes(want)) ?? null
  );
}

/** The first line of `body` that links to `title`. */
export function linkLine(body: string, title: string): string {
  const want = title.trim().toLowerCase();
  return (
    body
      .split("\n")
      .find((line) =>
        noteLinks(line).some((l) => l.title.toLowerCase() === want),
      ) ?? ""
  );
}
