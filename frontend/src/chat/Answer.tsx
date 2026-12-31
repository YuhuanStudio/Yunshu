/** A chat answer: its Markdown, in Taiwan's Traditional once finished when the setting asks, with the original a press away. */
import { useState } from "react";
import { Button } from "@yuhuanowo/yunui";
import { chatPrefs } from "../chat-prefs.ts";
import { t } from "../i18n/index.ts";
import { useLocalStore } from "../local-store.ts";
import type { WebSource } from "../stream";
import { useTaiwan } from "../zh-tw.ts";
import AnswerMarkdown, { linkCitations } from "./AnswerMarkdown";

export default function Answer({
  content,
  streaming,
  sources,
}: {
  content: string;
  streaming?: boolean;
  sources?: readonly WebSource[];
}) {
  const on = !!useLocalStore(chatPrefs).taiwan && !streaming;
  const linked = linkCitations(content, sources);
  const shown = useTaiwan(linked, on);
  const [original, setOriginal] = useState(false);
  return (
    <>
      <AnswerMarkdown
        linked
        streaming={streaming}
        sources={sources}
        content={original ? linked : shown}
      />
      {shown !== linked && (
        <Button
          size="sm"
          variant="ghost"
          className="-ml-3"
          aria-pressed={original}
          onClick={() => setOriginal(!original)}
          data-testid="zh-original"
        >
          {t(
            original
              ? "playground.zh.showConverted"
              : "playground.zh.showOriginal",
          )}
        </Button>
      )}
    </>
  );
}
