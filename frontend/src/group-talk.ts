import { mentionsIn } from "./group-mention.ts";
import type { Group, GroupMember, GroupMessage } from "./group-store.ts";

/** One message sets off at most this many answers: members can call on each other, not for ever. */
export const MAX_ANSWERS = 6;

const talks = (m: GroupMember) => m.kind !== "image";
/** Words of a role worth looking for in a message: "後端工程師" by its pairs, "Code reviewer" by its words. */
const cues = (role: string): string[] => {
  const low = role.toLocaleLowerCase();
  const out: string[] = low.match(/[a-z0-9]{4,}/g) ?? [];
  for (const run of low.match(/[\u3400-\u9fff]+/g) ?? [])
    for (let i = 0; i + 1 < run.length; i++) out.push(run.slice(i, i + 2));
  return out;
};

/** Who answers what you said: those named with "@"; else as the room is set. */
export function whoAnswers(group: Group, message: GroupMessage): string[] {
  const members = group.members.filter(talks);
  const named = members.filter((m) => message.to.includes(m.id));
  if (named.length) return named.map((m) => m.id);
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
  mentionsIn(text, group.members.filter(talks)).filter((id) => id !== from);

/** About 30k tokens of the room: the newest words go to a member, so a long room still gets answered. */
export const HEARD_CHARS = 60_000;

/** The room as one member hears it: its own words are the assistant's, everyone else's carry their names. */
export function heardBy(
  group: Group,
  member: GroupMember,
  messages: readonly GroupMessage[],
  you: string,
): { role: "user" | "assistant"; content: string }[] {
  const nameOf = (id?: string) =>
    id ? (group.members.find((m) => m.id === id)?.name ?? "?") : you;
  const out: { role: "user" | "assistant"; content: string }[] = [];
  let from = messages.length;
  for (let room = HEARD_CHARS; from > 0; from--) {
    room -= messages[from - 1]!.text.length;
    if (room < 0 && from < messages.length) break;
  }
  for (const m of messages.slice(from)) {
    // a handoff is a mark in the room, not something said
    if (!m.text || (m.handoff && !m.from)) continue;
    const role = m.from === member.id ? "assistant" : "user";
    const content =
      role === "assistant" ? m.text : `${nameOf(m.from)}: ${m.text}`;
    const last = out.at(-1);
    // one turn per side: what several people said in a row is one message
    if (last?.role === role) last.content += `\n\n${content}`;
    else out.push({ role, content });
  }
  // the engine answers a user's turn
  if (out.at(-1)?.role === "assistant")
    out.push({ role: "user", content: "…" });
  return out;
}
