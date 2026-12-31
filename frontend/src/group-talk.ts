import { mentionsIn } from "./group-mention.ts";
import type {
  Group,
  GroupMember,
  GroupMessage,
  RoomFile,
} from "./group-store.ts";

/** One message sets off at most this many answers: members can call on each other, not for ever. */
export const MAX_ANSWERS = 6;

export const draws = (m: GroupMember) => m.kind === "image";
const talks = (m: GroupMember) => !draws(m);
/** Words of a role worth looking for in a message: "後端工程師" by its pairs, "Code reviewer" by its words. */
const cues = (role: string): string[] => {
  const low = role.toLocaleLowerCase();
  const out: string[] = low.match(/[a-z0-9]{4,}/g) ?? [];
  for (const run of low.match(/[\u3400-\u9fff]+/g) ?? [])
    for (let i = 0; i + 1 < run.length; i++) out.push(run.slice(i, i + 2));
  return out;
};

/**
 * Who answers what you said: those named with "@"; else as the room is set, among the members who talk.
 * A member who draws answers unnamed only in a room that has nobody to talk.
 */
export function whoAnswers(group: Group, message: GroupMessage): string[] {
  const named = group.members.filter((m) => message.to.includes(m.id));
  if (named.length) return named.map((m) => m.id);
  const talkers = group.members.filter(talks);
  const members = talkers.length ? talkers : group.members;
  const lead = members.find((m) => m.id === group.lead) ?? members[0];
  if (!lead) return [];
  if (group.answers === "all")
    return [lead, ...members.filter((m) => m !== lead)].map((m) => m.id);
  if (group.answers === "auto") {
    const text = message.text.toLocaleLowerCase();
    const fit = (m: GroupMember) =>
      cues(`${m.role} ${m.notes}`).filter((c) => text.includes(c)).length;
    const best = [...members].sort((a, b) => fit(b) - fit(a))[0];
    if (best && fit(best) > 0) return [best.id];
  }
  return [lead.id];
}

/** Those a member called on in its answer, who have not just spoken. */
export const calledOn = (group: Group, from: string, text: string): string[] =>
  mentionsIn(text, group.members).filter((id) => id !== from);

/** The words a drawing member is asked to draw: what last called on it, without the "@names". */
export function drawPrompt(
  group: Group,
  member: GroupMember,
  messages: readonly GroupMessage[],
): string {
  const bare = (text: string) =>
    [...group.members]
      .sort((a, b) => b.name.length - a.name.length)
      .reduce(
        (rest, m) =>
          rest.replaceAll(
            new RegExp(
              `@${m.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`,
              "giu",
            ),
            " ",
          ),
        text,
      )
      .replace(/[ \t]+/g, " ")
      .trim();
  const said = messages.filter(
    (m) => m.from !== member.id && !m.handoff && m.text,
  );
  let asked = said.length - 1;
  while (
    asked >= 0 &&
    !said[asked]!.to.includes(member.id) &&
    !mentionsIn(said[asked]!.text, [member]).length
  )
    asked--;
  // only its name was said: it draws what was being talked about
  let words = "";
  for (let i = asked < 0 ? said.length - 1 : asked; i >= 0 && !words; i--)
    words = bare(said[i]!.text);
  return [words || group.about || group.name, member.notes]
    .filter(Boolean)
    .join("\n");
}

/** About 30k tokens of the room: the newest words go to a member, so a long room still gets answered. */
export const HEARD_CHARS = 60_000;

export type Part =
  | { type: "text"; text: string }
  | { type: "file"; file: { filename: string; file_data: string } }
  | { type: "image_url"; image_url: { url: string } };

/** What one file of a message is to the member hearing it: the file itself, a line about it, or both. */
export type Hear = (file: RoomFile) => { part?: Part; note?: string };

/** The newest messages a member hears: as many as fit. */
export function inEarshot(
  messages: readonly GroupMessage[],
): readonly GroupMessage[] {
  let from = messages.length;
  for (let room = HEARD_CHARS; from > 0; from--) {
    room -= messages[from - 1]!.text.length;
    if (room < 0 && from < messages.length) break;
  }
  return messages.slice(from);
}

/** The room as one member hears it: its own words are the assistant's, everyone else's carry their names. */
export function heardBy(
  group: Group,
  member: GroupMember,
  messages: readonly GroupMessage[],
  you: string,
  hear?: Hear,
): { role: "user" | "assistant"; content: string | Part[] }[] {
  const nameOf = (id?: string) =>
    id ? (group.members.find((m) => m.id === id)?.name ?? "?") : you;
  const out: {
    role: "user" | "assistant";
    text: string;
    parts: Part[];
  }[] = [];
  for (const m of inEarshot(messages)) {
    const files = hear ? (m.files ?? []).map(hear) : [];
    // a handoff is a mark in the room, not something said
    if ((!m.text && !files.length) || (m.handoff && !m.from)) continue;
    const role = m.from === member.id ? "assistant" : "user";
    const words = [m.text, ...files.map((f) => f.note)]
      .filter(Boolean)
      .join("\n");
    const text = role === "assistant" ? words : `${nameOf(m.from)}: ${words}`;
    const parts =
      role === "assistant" ? [] : files.flatMap((f) => f.part ?? []);
    const last = out.at(-1);
    // one turn per side: what several people said in a row is one message
    if (last?.role === role) {
      last.text += `\n\n${text}`;
      last.parts.push(...parts);
    } else out.push({ role, text, parts });
  }
  // the engine answers a user's turn
  if (out.at(-1)?.role === "assistant")
    out.push({ role: "user", text: "…", parts: [] });
  return out.map(({ role, text, parts }) => ({
    role,
    content: parts.length ? [{ type: "text" as const, text }, ...parts] : text,
  }));
}
