/** A voice in the page's language: its name, the line under it, what the closed control adds and the tooltip. */
import { has, t, tr } from "../i18n/index.ts";
import { voiceName } from "../studio/studio-lib.ts";
import { languageName, qualityStep, type Voice } from "./voices.ts";

export function voiceTitle(v: Voice): string {
  // a voice named by nothing but its language is called by the language
  if (v.kind === "reference") return voiceName(v.id);
  return v.name?.trim() || voiceName(v.id);
}

const genderWord = (v: Voice): string =>
  v.gender === "female"
    ? t("studio.voice.female")
    : v.gender === "male"
      ? t("studio.voice.male")
      : "";

export function voiceLine(v: Voice, locale: string): string {
  const gender = genderWord(v);
  if (v.kind === "reference") {
    const language = v.languages[0] ? languageName(v.languages[0], locale) : "";
    return gender
      ? t("studio.voice.builtInWith", { language, gender })
      : t("studio.voice.builtIn", { language });
  }
  const parts: string[] = [];
  if (v.custom) parts.push(t("studio.voice.custom"));
  if (gender) parts.push(gender);
  // i18n-keys: studio.voice.dialect.
  if (v.dialect) parts.push(tr(`studio.voice.dialect.${v.dialect}`));
  if (v.description) {
    const key = `studio.voice.said.${v.description.code}`;
    // i18n-keys: studio.voice.said.
    parts.push(has(key) ? tr(key) : v.description.text);
  }
  // i18n-keys: studio.voice.pitch.
  if (v.pitch) parts.push(tr(`studio.voice.pitch.${v.pitch}`));
  const step = qualityStep(v.grade);
  // i18n-keys: studio.voice.quality.
  if (step) parts.push(tr(`studio.voice.quality.${step}`));
  if (!v.languages.length && v.speaks.length)
    parts.push(
      t("studio.voice.speaks", {
        languages: new Intl.ListFormat(locale).format(
          v.speaks.map((l) => languageName(l, locale)),
        ),
      }),
    );
  return parts.join(" · ");
}

/** What the closed control says beside the name: whose language and which gender. */
export function voiceEssence(v: Voice, locale: string): string {
  if (v.custom) return t("studio.voice.custom");
  const gender = genderWord(v);
  // a voice called by its language does not say it twice
  if (v.kind === "reference" || !v.languages[0]) return gender;
  const language = languageName(v.languages[0], locale);
  return gender ? t("studio.voice.essence", { language, gender }) : language;
}

/** The one line of the closed row: whose language and which gender, and how good the maker says it is. */
export function voiceSummary(v: Voice, locale: string): string {
  if (!v.languages[0] || v.kind === "reference") return voiceLine(v, locale);
  const step = qualityStep(v.grade);
  return [
    voiceEssence(v, locale),
    // i18n-keys: studio.voice.quality.
    step ? tr(`studio.voice.quality.${step}`) : "",
  ]
    .filter(Boolean)
    .join(" · ");
}

/** The tooltip of a row: the line in full, the maker's own letter, and where a measurement comes from. */
export function voiceNote(v: Voice, locale: string): string {
  return [
    voiceLine(v, locale),
    v.grade ? t("studio.voice.gradeNote", { grade: v.grade }) : "",
    v.pitch ? t("studio.voice.measured") : "",
  ]
    .filter(Boolean)
    .join("\n");
}
