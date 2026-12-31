/** The engine's voice list: what it says of each voice, how the list is grouped, searched and worded. No DOM. */

export interface Voice {
  id: string;
  /** The name the engine or the person gave; absent for a list that says ids only. */
  name?: string;
  custom: boolean;
  kind: string;
  languages: string[];
  /** Every language a many-tongued voice speaks. */
  speaks: string[];
  gender?: string;
  grade?: string;
  dialect?: string;
  pitch?: string;
  /** The maker's own words about the voice, with the code a page words them by. */
  description?: { code: string; text: string };
  aliasOf?: string;
  /** Other names the engine takes for this voice (OpenAI's). */
  aliases: string[];
  preview: boolean;
}

const text = (v: unknown): string | undefined =>
  typeof v === "string" && v ? v : undefined;
const list = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
const record = (v: unknown): Record<string, unknown> =>
  v && typeof v === "object" ? (v as Record<string, unknown>) : {};

export function parseVoices(payload: unknown): Voice[] {
  const rows = record(payload).data;
  return (Array.isArray(rows) ? rows : []).flatMap((raw) => {
    const v = record(raw);
    const id = text(v.id);
    if (!id) return [];
    const said = record(v.description);
    const words = text(said.text);
    const custom = id.startsWith("voice_");
    return [
      {
        id,
        name: text(v.name),
        custom,
        kind: text(v.kind) ?? (custom ? "custom" : "builtin"),
        languages: list(v.languages),
        speaks: list(v.speaks),
        gender: text(v.gender),
        grade: text(v.grade),
        dialect: text(v.dialect),
        pitch: text(record(v.pitch).band),
        description: words
          ? { code: text(said.code) ?? "", text: words }
          : undefined,
        aliasOf: text(v.alias_of),
        aliases: list(v.aliases),
        preview: v.preview === true,
      },
    ];
  });
}

/** The voices a list offers: an alias of another is not a second choice. */
export const offered = (voices: readonly Voice[]): Voice[] =>
  voices.filter((v) => !v.aliasOf);

/** The entry a chosen id stands for. */
export const chosen = (
  voices: readonly Voice[],
  id: string,
): Voice | undefined => {
  const hit =
    voices.find((v) => v.id === id) ??
    voices.find((v) => v.aliases.includes(id));
  return hit?.aliasOf ? voices.find((v) => v.id === hit.aliasOf) : hit;
};

const main = (tag: string) => tag.toLowerCase().split("-")[0];

/** A language's name in the page's language ("American English", "中文"). */
export function languageName(tag: string, locale: string): string {
  const names = new Intl.DisplayNames(locale, {
    type: "language",
    fallback: "code",
  });
  return names.of(tag) ?? tag;
}

/** "custom", a language tag, "multi" (many tongues, none its own) or "other" (the maker does not say). */
export function groupOf(v: Voice): string {
  if (v.custom) return "custom";
  return v.languages[0] ?? (v.speaks.length ? "multi" : "other");
}

export interface VoiceGroup {
  key: string;
  voices: Voice[];
}

/** A maker's letter grade as one of four steps, 1 the best; 0 where there is none. */
export function qualityStep(grade: string | undefined): 0 | 1 | 2 | 3 | 4 {
  const letter = grade?.[0];
  return letter === "A"
    ? 1
    : letter === "B"
      ? 2
      : letter === "C"
        ? 3
        : letter === "D" || letter === "F"
          ? 4
          : 0;
}

/** Higher is better; a voice without a grade stands behind the graded ones. */
const gradeValue = (grade: string | undefined): number =>
  grade
    ? "FDCBA".indexOf(grade[0]!) * 3 +
      (grade[1] === "+" ? 1 : grade[1] === "-" ? -1 : 0)
    : -2;

/** The person's own first, then the page's language, then the others by name; unnamed languages last. */
export function grouped(
  voices: readonly Voice[],
  locale: string,
): VoiceGroup[] {
  const groups = new Map<string, Voice[]>();
  for (const v of voices) {
    const key = groupOf(v);
    const rows = groups.get(key);
    if (rows) rows.push(v);
    else groups.set(key, [v]);
  }
  const rank = (key: string) =>
    key === "custom"
      ? 0
      : key === "multi"
        ? 3
        : key === "other"
          ? 4
          : main(key) === main(locale)
            ? 1
            : 2;
  return [...groups]
    .map(([key, rows]) => ({
      key,
      voices: rows.sort((a, b) => gradeValue(b.grade) - gradeValue(a.grade)),
    }))
    .sort(
      (a, b) =>
        rank(a.key) - rank(b.key) ||
        languageName(a.key, locale).localeCompare(
          languageName(b.key, locale),
          locale,
        ),
    );
}

/** The language a sample is spoken in: the voice's own, or the page's for a voice with none of its own. */
export function sampleLanguage(v: Voice, locale: string): string {
  const own = v.languages[0];
  if (own) return main(own) === main(locale) ? locale : own;
  return !v.speaks.length || v.speaks.some((l) => main(l) === main(locale))
    ? locale
    : "en";
}

export function matches(v: Voice, query: string, words: string): boolean {
  const q = query.trim().toLowerCase();
  return !q || `${v.name ?? ""} ${v.id} ${words}`.toLowerCase().includes(q);
}

/** The size at which a list gets its search, language filter and headings. */
export const LONG = 8;

/** A voice known by its name only. */
export const bare = (id: string): Voice => ({
  id,
  custom: id.startsWith("voice_"),
  kind: id.startsWith("voice_") ? "custom" : "builtin",
  languages: [],
  speaks: [],
  aliases: [],
  preview: true,
});

/**
 * The voices of a model that speaks its own answers: the card names them, the engine's list says what each is. The
 * person's saved voices are a speech model's, not this one's.
 */
export function ownVoices(
  listed: readonly Voice[] | null,
  names: readonly string[],
): Voice[] {
  const built = (listed ?? []).filter((v) => !v.custom);
  if (!names.length) return built;
  return names.map((id) => built.find((v) => v.id === id) ?? bare(id));
}
