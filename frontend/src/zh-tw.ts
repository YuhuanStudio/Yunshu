/**
 * Simplified Chinese to Taiwan's Traditional, in Taiwan's words (OpenCC `s2twp`), in the browser. The dictionaries are
 * fetched only when the setting is on and there is Chinese to convert. Code, links and addresses are left as they are,
 * and so is Japanese.
 */
import { useEffect, useMemo, useState } from "react";
import { getLocale } from "./i18n/index.ts";

type Convert = (text: string) => string;
type Converters = { words: Convert; letters: Convert };
let loading: Promise<Converters> | undefined;
/** Once they are here, a text is converted while it is drawn. */
let here: Converters | undefined;
const converters = () =>
  (loading ??= Promise.all([
    import("opencc-js/core"),
    import("opencc-js/from/cn"),
    import("opencc-js/to/twp"),
    import("opencc-js/to/tw"),
  ]).then(
    ([core, cn, twp, tw]) =>
      (here = {
        words: core.ConverterFactory(cn.default, twp.default),
        letters: core.ConverterFactory(cn.default, tw.default),
      }),
  ));

/** Characters Traditional text also writes: on their own they do not make a text Simplified. */
const BOTH = new Set(
  // i18n-ignore
  "\u53f0\u540e\u91cc\u9762\u5e72\u53ea\u4e8e\u4e48\u624d\u5236\u7cfb\u590d\u8303\u6e38\u5e76\u4e91\u8868\u51b2\u522e\u677f\u4e11\u51fa\u51e0\u5377\u6597\u8c37\u56f0\u90c1\u677e\u80e1\u987b\u5f81\u75c7\u81f4\u949f\u5411\u56de\u5468\u51c6\u4e86\u7740\u5408\u540c\u5403\u7fa4\u4e3a",
);
const HAN = /[\u3400-\u9fff]/;
const KANA = /[\u3040-\u30ff]/;

/** Code blocks, inline code, link addresses and bare addresses stand as they are. */
const KEEP =
  /(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|``[\s\S]*?(?:``|$)|`[^`\n]*(?:`|(?=\n)|$)|\]\([^)\n]*(?:\)|$)|<?https?:\/\/[^\s<>)\]，。、；！？「」『』（）]+>?)/g;

const toConvert = (text: string) => HAN.test(text) && !KANA.test(text);

function convert(text: string, { words, letters }: Converters): string {
  const parts = text.split(KEEP);
  const simplified = parts.some(
    (p, i) =>
      i % 2 === 0 &&
      [...p].some((c) => HAN.test(c) && !BOTH.has(c) && letters(c) !== c),
  );
  if (!simplified) return text;
  const done = parts.map((p, i) => (i % 2 ? p : words(p))).join("");
  // the dictionaries write the formal letter of "Taiwan" and "Tainan"; people write the plain one, as the text did
  // i18n-ignore: dictionary characters, not interface text
  return text.includes("\u81fa") ? done : done.replaceAll("\u81fa", "\u53f0");
}

export async function toTaiwan(text: string): Promise<string> {
  return toConvert(text) ? convert(text, await converters()) : text;
}

/** What is spoken has no script of its own: a page in Taiwan's Traditional writes it so, whatever the model wrote. */
export const speechInTaiwan = () => getLocale() === "zh-TW";

/** Words of a call as they are kept: the captions were shown so, and the dictionaries are here since. */
export const spokenAsShown = (text: string): string =>
  here && speechInTaiwan() && toConvert(text) ? convert(text, here) : text;

/** The converted text; the original while the dictionaries are fetched, and when the setting is off. */
export function useTaiwan(text: string, on: boolean): string {
  const [, arrived] = useState(!!here);
  const wanted = on && toConvert(text);
  useEffect(() => {
    if (!wanted || here) return;
    let live = true;
    converters().then(
      () => live && arrived(true),
      () => {},
    );
    return () => {
      live = false;
    };
  }, [wanted]);
  const ready = here;
  // words that are still arriving are converted as they are drawn: the other script never shows in between
  return useMemo(
    () => (wanted && ready ? convert(text, ready) : text),
    [text, wanted, ready],
  );
}
