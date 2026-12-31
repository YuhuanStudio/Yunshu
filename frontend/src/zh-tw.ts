/**
 * Simplified Chinese to Taiwan's Traditional, in Taiwan's words (OpenCC `s2twp`), in the browser. The dictionaries are
 * fetched only when the setting is on and there is Chinese to convert. Code, links and addresses are left as they are,
 * and so is Japanese.
 */
import { useEffect, useState } from "react";

type Convert = (text: string) => string;
let loading: Promise<{ words: Convert; letters: Convert }> | undefined;
const converters = () =>
  (loading ??= Promise.all([
    import("opencc-js/core"),
    import("opencc-js/from/cn"),
    import("opencc-js/to/twp"),
    import("opencc-js/to/tw"),
  ]).then(([core, cn, twp, tw]) => ({
    words: core.ConverterFactory(cn.default, twp.default),
    letters: core.ConverterFactory(cn.default, tw.default),
  })));

/** Characters Traditional text also writes: on their own they do not make a text Simplified. */
const BOTH = new Set(
  // i18n-ignore
  "\u53f0\u540e\u91cc\u9762\u5e72\u53ea\u4e8e\u4e48\u624d\u5236\u7cfb\u590d\u8303\u6e38\u5e76\u4e91\u8868\u51b2\u522e\u677f\u4e11\u51fa\u51e0\u5377\u6597\u8c37\u56f0\u90c1\u677e\u80e1\u987b\u5f81\u75c7\u81f4\u949f\u5411\u56de\u5468\u51c6\u4e86\u7740\u5408\u540c\u5403\u7fa4\u4e3a",
);
const HAN = /[\u3400-\u9fff]/;
const KANA = /[\u3040-\u30ff]/;

/** Code blocks, inline code, link addresses and bare addresses stand as they are. */
const KEEP =
  /(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`[^`\n]*`|\]\([^)\n]*\)|<?https?:\/\/[^\s<>)\]，。、；！？「」『』（）]+>?)/g;

export async function toTaiwan(text: string): Promise<string> {
  if (!HAN.test(text) || KANA.test(text)) return text;
  const { words, letters } = await converters();
  const parts = text.split(KEEP);
  const simplified = parts.some(
    (p, i) =>
      i % 2 === 0 &&
      [...p].some((c) => HAN.test(c) && !BOTH.has(c) && letters(c) !== c),
  );
  if (!simplified) return text;
  return parts.map((p, i) => (i % 2 ? p : words(p))).join("");
}

/** The converted text once it is ready; the original until then, and when the setting is off. */
export function useTaiwan(text: string, on: boolean): string {
  const [done, setDone] = useState<{ from: string; to: string } | null>(null);
  useEffect(() => {
    if (!on) return;
    let live = true;
    toTaiwan(text).then(
      (to) => live && setDone({ from: text, to }),
      () => {},
    );
    return () => {
      live = false;
    };
  }, [text, on]);
  return on && done?.from === text ? done.to : text;
}
