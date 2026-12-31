/**
 * What a result can go on to, offered only where the engine can do it now. One list for every page: the chat's answers,
 * its pictures and recordings, and the Studio's results.
 */
import { createElement, type ReactNode } from "react";
import { toast } from "@yuhuanowo/yunui";
import {
  AudioLines,
  Captions,
  ImagePlus,
  Languages,
  MessageSquare,
  NotebookPen,
  Pencil,
  ScanText,
  Users,
  Volume2,
} from "lucide-react";
import { give } from "../handoff.ts";
import { loadWorkMessages, t } from "../i18n/index.ts";
import {
  currentCards,
  serves,
  takes,
  type ModelRow,
  type ModelSays,
} from "../model-takes.ts";
import { addNote, freeTitle, noteStore, openNote } from "../noteStore.ts";
import { groupStore } from "../group-store.ts";
import { dataBlob } from "./media.ts";

export type Subject =
  | { kind: "image"; url: string; name: string }
  | { kind: "audio" | "video"; url: string; name: string; text?: string }
  | { kind: "text"; text: string; name?: string };

export interface ContinueItem {
  id: string;
  label: string;
  icon: ReactNode;
  run: () => void;
}

export interface ContinueEnv {
  models: readonly ModelRow[];
  cards: ReadonlyMap<string, ModelSays>;
  /** Where the menu stands: what would only lead back there is left out. */
  here?: "chat" | "image" | "transcribe" | "speech" | "read";
  /** The place can show a translation under these words. */
  onTranslate?: () => void;
  /** The chat can change a picture itself. */
  onEdit?: (url: string, name: string) => void;
}

const icon = (of: typeof Pencil) => createElement(of, { size: 14 });

/** The blob of a data or object URL, as a named file. */
const asFile = async (url: string, name: string) => {
  const blob = url.startsWith("data:")
    ? dataBlob(url)
    : await (await fetch(url)).blob();
  return new File([blob], name, { type: blob.type });
};
const hand = (
  url: string,
  name: string,
  to: (file: File) => Parameters<typeof give>[0],
) =>
  void asFile(url, name).then(
    (file) => give(to(file)),
    () => toast.error(t("playground.continue.unreadable")),
  );

export function continueItems(
  subject: Subject,
  { models, cards, here, onEdit, onTranslate }: ContinueEnv,
): ContinueItem[] {
  const can = (role: Parameters<typeof serves>[1]) =>
    models.some((m) => serves(m, role, cards.get(m.id)));
  const chats = models.filter((m) =>
    cards.get(m.id)?.endpoints
      ? cards.get(m.id)!.endpoints!.includes("/v1/chat/completions")
      : ["llm", "vlm", "omni", "chat"].includes(m.kind),
  );
  const items: ContinueItem[] = [];
  const add = (id: string, label: string, of: typeof Pencil, run: () => void) =>
    items.push({ id, label, icon: icon(of), run });
  const groups = [...groupStore.get()].slice(-3);
  const toGroups = (send: (group: string) => void) =>
    groups.forEach((g) =>
      add(
        `group-${g.id}`,
        t("playground.continue.group", { name: g.name }),
        Users,
        () => send(g.id),
      ),
    );

  if (subject.kind === "image") {
    const { url, name } = subject;
    if (can("edit")) {
      add("edit", t("playground.continue.edit"), Pencil, () =>
        onEdit ? onEdit(url, name) : give({ to: "chat", edit: { url, name } }),
      );
      if (here !== "image")
        add("source", t("playground.continue.source"), ImagePlus, () =>
          hand(url, name, (file) => ({ to: "image", file })),
        );
    }
    if (chats.some((m) => takes(m, "image", cards.get(m.id))))
      add("ask", t("playground.continue.ask"), MessageSquare, () =>
        hand(url, name, (file) => ({
          to: "chat",
          files: [file],
          fresh: here !== "chat",
        })),
      );
    if (here !== "read" && can("read"))
      add("read", t("playground.continue.readText"), ScanText, () =>
        hand(url, name, (file) => ({ to: "read", file })),
      );
    toGroups((group) =>
      hand(url, name, (file) => ({ to: "group", group, file })),
    );
    return items;
  }
  if (subject.kind === "audio" || subject.kind === "video") {
    const { url, name, text } = subject;
    if (here !== "transcribe" && can("transcribe"))
      add("transcribe", t("playground.continue.transcribe"), Captions, () =>
        hand(url, name, (file) => ({ to: "transcribe", file })),
      );
    if (
      here !== "chat" &&
      chats.length &&
      (can("transcribe") ||
        chats.some((m) => takes(m, "audio", cards.get(m.id))))
    )
      add("ask", t("playground.continue.ask"), MessageSquare, () =>
        hand(url, name, (file) => ({ to: "chat", files: [file], fresh: true })),
      );
    if (text?.trim()) items.push(...textItems(text, name));
    return items;
  }
  const rest = subject as Extract<Subject, { kind: "text" }>;
  return textItems(rest.text, rest.name);

  function textItems(text: string, name?: string): ContinueItem[] {
    const before = items.length;
    if (chats.length && onTranslate)
      add("translate", t("playground.translate.title"), Languages, onTranslate);
    if (chats.length)
      add("text-chat", t("playground.continue.toChat"), MessageSquare, () =>
        give({ to: "chat", text, fresh: here !== "chat" }),
      );
    add("note", t("playground.continue.note"), NotebookPen, () => {
      void loadWorkMessages().then(() => {
        const title = freeTitle(
          noteStore.get().notes,
          (name ?? text)
            .replace(/[#*_`>\n]+/g, " ")
            .trim()
            .slice(0, 40) || t("playground.continue.untitled"),
        );
        // in front when Notes is opened, not only a line in its list
        openNote(addNote(title, { body: text }).id, { newTab: true });
        toast.success(
          t("playground.continue.noted", { name: title }),
          undefined,
          {
            action: {
              label: t("playground.continue.openNote"),
              onClick: () => (location.hash = "#/notes"),
            },
          },
        );
      });
    });
    if (here !== "speech" && can("speak"))
      add(
        "speak",
        t("playground.continue.speak"),
        here === "chat" ? AudioLines : Volume2,
        () => give({ to: "speech", text }),
      );
    toGroups((group) => give({ to: "group", group, text }));
    return items.splice(before);
  }
}

/** For the chat's reply menu, which builds its items as it draws. */
export const cards = currentCards;
