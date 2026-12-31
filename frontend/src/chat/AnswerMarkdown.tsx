import { SourceFavicon } from "@yuhuanowo/yunui/chat";
import { InlineCitation, MarkdownRenderer } from "@yuhuanowo/yunui/content";
import type { WebSource } from "../stream";
import { useSiteIcons } from "../icon-connection";
import { sourceHost } from "../web-search";

const CITE = "#cite-";
const MARK = /^\[\d+(?:\s*,\s*\d+)*\]$/;

/** Characters that can tell two texts apart: Latin words and CJK character pairs. */
function terms(text: string): Set<string> {
  const out = new Set<string>();
  const lower = text.toLowerCase();
  for (const w of lower.match(/[a-z0-9]{3,}/g) ?? []) out.add(w);
  for (const run of lower.match(/[㐀-鿿]+/g) ?? [])
    for (let i = 0; i + 1 < run.length; i++) out.add(run.slice(i, i + 2));
  return out;
}

/** End offsets of the sentences outside code fences; the answer's end when it has none. */
function sentenceEnds(content: string): { start: number; end: number }[] {
  const out: { start: number; end: number }[] = [];
  const fence = /```[\s\S]*?(?:```|$)/g;
  const fenced: [number, number][] = [];
  for (let m = fence.exec(content); m; m = fence.exec(content))
    fenced.push([m.index, m.index + m[0].length]);
  const inFence = (i: number) => fenced.some(([a, b]) => i >= a && i < b);
  const end = /[^\n。！？.!?]*(?:[。！？]+|[.!?]+(?=\s|$))/g;
  for (let m = end.exec(content); m; m = end.exec(content)) {
    const stop = m.index + m[0].length;
    if (m[0].trim() && !inFence(m.index))
      out.push({ start: m.index, end: stop });
  }
  return out;
}

/** Turn a reply's citations into fragment links that `AnswerMarkdown` draws as YunUI InlineCitation chips (favicon and domain).
 *  Where the server gave the span of the `[n]` mark the chip replaces it; where it did not (Responses, Messages) the chip
 *  goes at the end of the sentence that shares the most words with the source's title, else the end of the answer. */
export function linkCitations(
  content: string,
  sources: readonly WebSource[] | undefined,
): string {
  if (!sources?.length || !content) return content;
  const ops: { start: number; end: number; index: number }[] = [];
  let sentences: { start: number; end: number }[] | undefined;
  sources.forEach((src, index) => {
    if (src.start !== undefined && src.end !== undefined) {
      if (
        src.end <= content.length &&
        MARK.test(content.slice(src.start, src.end))
      )
        ops.push({ start: src.start, end: src.end, index });
      return;
    }
    sentences ??= sentenceEnds(content);
    const want = terms(`${src.title} ${sourceHost(src.url)}`);
    let best = -1;
    let at = content.trimEnd().length;
    sentences.forEach((s) => {
      let score = 0;
      for (const w of terms(content.slice(s.start, s.end)))
        if (want.has(w)) score++;
      if (score > best && score > 0) {
        best = score;
        at = s.end;
      }
    });
    ops.push({ start: at, end: at, index });
  });
  ops.sort((a, b) => a.start - b.start || a.index - b.index);
  let out = "";
  let pos = 0;
  for (const op of ops) {
    if (op.start < pos) continue;
    out +=
      content.slice(pos, op.start) + `[${op.index + 1}](${CITE}${op.index})`;
    pos = op.end;
  }
  return out + content.slice(pos);
}

/** The reply as Markdown, with citations as inline chips (favicon and domain) that preview and open their source. */
export default function AnswerMarkdown({
  content,
  streaming,
  sources,
  linked,
}: {
  content: string;
  streaming?: boolean;
  sources?: readonly WebSource[];
  /** The citations are already links in `content`. */
  linked?: boolean;
}) {
  const siteIcon = useSiteIcons();
  return (
    <MarkdownRenderer
      tableActions
      streaming={streaming}
      content={linked ? content : linkCitations(content, sources)}
      renderLink={({ href }) => {
        if (!href?.startsWith(CITE)) return undefined;
        const src = sources?.[Number(href.slice(CITE.length))];
        if (!src) return undefined;
        const host = sourceHost(src.url);
        return (
          <InlineCitation
            label={host}
            title={src.title}
            meta={host}
            icon={<SourceFavicon src={siteIcon(host)} size={14} />}
            onOpen={() => window.open(src.url, "_blank", "noopener,noreferrer")}
          />
        );
      }}
    />
  );
}
