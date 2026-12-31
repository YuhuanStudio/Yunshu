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
    ? t("common.voice.female")
    : v.gender === "male"
      ? t("common.voice.male")
      : "";

export function voiceLine(v: Voice, locale: string): string {
  const gender = genderWord(v);
  if (v.kind === "reference") {
    const language = v.languages[0] ? languageName(v.languages[0], locale) : "";
    return gender
      ? t("common.voice.builtInWith", { language, gender })
      : t("common.voice.builtIn", { language });
  }
  const parts: string[] = [];
  if (v.custom) parts.push(t("common.voice.custom"));
  if (gender) parts.push(gender);
  // i18n-keys: common.voice.dialect.
  if (v.dialect) parts.push(tr(`common.voice.dialect.${v.dialect}`));
  if (v.description) {
    const key = `common.voice.said.${v.description.code}`;
    // i18n-keys: common.voice.said.
    parts.push(has(key) ? tr(key) : v.description.text);
  }
  // i18n-keys: common.voice.pitch.
  if (v.pitch) parts.push(tr(`common.voice.pitch.${v.pitch}`));
  const step = qualityStep(v.grade);
  // i18n-keys: common.voice.quality.
  if (step) parts.push(tr(`common.voice.quality.${step}`));
  if (!v.languages.length && v.speaks.length)
    parts.push(
      t("common.voice.speaks", {
        languages: new Intl.ListFormat(locale).format(
          v.speaks.map((l) => languageName(l, locale)),
        ),
      }),
    );
  return parts.join(" · ");
}

/** What the closed control says beside the name: whose language and which gender. */
export function voiceEssence(v: Voice, locale: string): string {
  if (v.custom) return t("common.voice.custom");
  const gender = genderWord(v);
  // a voice called by its language does not say it twice
  if (v.kind === "reference" || !v.languages[0]) return gender;
  const language = languageName(v.languages[0], locale);
  return gender ? t("common.voice.essence", { language, gender }) : language;
}

/** The one line of the closed row: whose language and which gender, and how good the maker says it is. */
export function voiceSummary(v: Voice, locale: string): string {
  if (!v.languages[0] || v.kind === "reference") return voiceLine(v, locale);
  const step = qualityStep(v.grade);
  return [
    voiceEssence(v, locale),
    // i18n-keys: common.voice.quality.
    step ? tr(`common.voice.quality.${step}`) : "",
  ]
    .filter(Boolean)
    .join(" · ");
}

/** The tooltip of a row: the line in full, the maker's own letter, and where a measurement comes from. */
export function voiceNote(v: Voice, locale: string): string {
  return [
    voiceLine(v, locale),
    v.grade ? t("common.voice.gradeNote", { grade: v.grade }) : "",
    v.pitch ? t("common.voice.measured") : "",
  ]
    .filter(Boolean)
    .join("\n");
}
