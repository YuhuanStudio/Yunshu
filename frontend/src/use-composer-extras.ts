import { useState } from "react";
import type { ChatComposerProps } from "@yuhuanowo/yunui/chat";
import { t } from "./i18n/index.ts";
import { number } from "./i18n/format.ts";
import { randomId } from "./secure-context.ts";

/** A paste longer than this becomes an attachment card instead of filling the prompt. */
const LONG_PASTE = 1500;

/**
 * What the composer holds beside its words, the same in every chat of the console: messages waiting for the reply
 * in progress, long pastes and the passage being answered. The host keeps the words and does the sending.
 */
export function useComposerExtras<T>(
  /** Stops the reply being written; what is then at the head of the queue goes next. */
  interrupt?: () => void,
  /** Whose messages these are, where one composer serves several chats: only those are shown and sent. */
  mine: (extra: T) => boolean = () => true,
) {
  const [waiting, setQueue] = useState<
      { id: string; text: string; extra: T }[]
    >([]),
    [pastes, setPastes] = useState<
      { id: string; name: string; meta: string; text: string }[]
    >([]),
    [quote, setQuote] = useState<{ text: string; messageId?: string }>();
  const queue = waiting.filter((q) => mine(q.extra));
  const queueProps: ChatComposerProps["queue"] = queue.length
    ? {
        items: queue.map((q) => ({ id: q.id, text: q.text })),
        onEdit: (id, text) =>
          setQueue((q) => q.map((x) => (x.id === id ? { ...x, text } : x))),
        onRemove: (id) => setQueue((q) => q.filter((x) => x.id !== id)),
        onSendNow: interrupt
          ? (id) => {
              setQueue((q) => [
                ...q.filter((x) => x.id === id),
                ...q.filter((x) => x.id !== id),
              ]);
              interrupt();
            }
          : undefined,
        onReorder: (ids) =>
          setQueue((q) => [
            ...ids.map((id) => q.find((x) => x.id === id)!),
            ...q.filter((x) => !ids.includes(x.id)),
          ]),
      }
    : undefined;
  const longPaste: ChatComposerProps["longPaste"] = {
    over: LONG_PASTE,
    items: pastes,
    onPaste: (text) =>
      setPastes((all) => [
        ...all,
        {
          id: randomId(),
          name: t("playground.composer.pasted"),
          meta: t("playground.composer.characters", {
            n: number(text.length, 0),
          }),
          text,
        },
      ]),
    onRemove: (id) => setPastes((all) => all.filter((x) => x.id !== id)),
  };
  return {
    queue,
    queueProps,
    longPaste,
    hasPastes: pastes.length > 0,
    quoteProps: quote && {
      text: quote.text,
      onRemove: () => setQuote(undefined),
    },
    onQuote: (selection: { text: string; messageId?: string }) =>
      setQuote(selection),
    /** The words and the long pastes as one message, after the quoted passage. */
    compose(draft: string) {
      const text = [draft.trim(), ...pastes.map((p) => p.text)]
        .filter(Boolean)
        .join("\n\n");
      return quote
        ? `${quote.text.replace(/^/gm, "> ")}\n\n${text}`.trim()
        : text;
    },
    /** The composer was emptied into a message. */
    taken() {
      setPastes([]);
      setQuote(undefined);
    },
    wait(text: string, extra: T) {
      setQueue((q) => [...q, { id: randomId(), text, extra }]);
    },
    /** A stopped reply sends nothing unasked: what waited comes out, for the host to put back in the composer. */
    drain() {
      if (queue.length)
        setQueue((q) => q.filter((x) => !queue.some((y) => y.id === x.id)));
      return queue;
    },
    /** The cards beside the words, to be kept with the chat they were made in. */
    cards: { pastes, quote },
    showCards(kept?: { pastes: typeof pastes; quote: typeof quote }) {
      setPastes(kept?.pastes ?? []);
      setQuote(kept?.quote);
    },
    /** The message at the head leaves the queue to be sent. */
    next() {
      const head = queue[0];
      if (head) setQueue((q) => q.filter((x) => x.id !== head.id));
      return head;
    },
  };
}
