/** A voice's line in the page's language: gender, accent, how it sounds, pitch and the maker's grade. */
import { has, t, tr } from "../i18n/index.ts";
import { voiceName } from "../studio/studio-lib.ts";
import { languageName, type Voice } from "./voices.ts";

export function voiceTitle(v: Voice): string {
  // a voice named by nothing but its language is called by the language
  if (v.kind === "reference") return voiceName(v.id);
  return v.name?.trim() || voiceName(v.id);
}

export function voiceLine(v: Voice, locale: string): string {
  const parts: string[] = [];
  if (v.custom) parts.push(t("common.voice.custom"));
  if (v.kind === "reference") parts.push(t("common.voice.reference"));
  if (v.gender === "female") parts.push(t("common.voice.female"));
  if (v.gender === "male") parts.push(t("common.voice.male"));
  // i18n-keys: common.voice.dialect.
  if (v.dialect) parts.push(tr(`common.voice.dialect.${v.dialect}`));
  if (v.description) {
    const key = `common.voice.said.${v.description.code}`;
    // i18n-keys: common.voice.said.
    parts.push(has(key) ? tr(key) : v.description.text);
  }
  // i18n-keys: common.voice.pitch.
  if (v.pitch) parts.push(tr(`common.voice.pitch.${v.pitch}`));
  if (v.grade) parts.push(t("common.voice.grade", { grade: v.grade }));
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
