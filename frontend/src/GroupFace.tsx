import { AgentAvatar, AgentAvatarGroup } from "@yuhuanowo/yunui/ai";
import { ChosenMark, hasMark } from "./ChosenMark.tsx";
import type { Group, GroupMember } from "./group-store.ts";

const ink = (m: GroupMember) => `var(--scheme-${m.color}-600)`;

export function MemberFace({
  member,
  size = 28,
  working,
}: {
  member: Pick<GroupMember, "id" | "color">;
  size?: 20 | 28 | 36 | 44;
  /** It is answering now. */
  working?: boolean;
}) {
  return (
    <AgentAvatar
      seed={member.id}
      tone="color"
      color={`var(--scheme-${member.color}-600)`}
      size={size}
      state={working ? "working" : undefined}
    />
  );
}

/** A group's face: its chosen icon, or else its members' marks as one, the lead first. */
export function GroupFace({
  group,
  size = 36,
  working,
}: {
  group: Pick<Group, "members" | "lead" | "icon" | "color" | "picture"> & {
    id: string;
  };
  size?: number;
  /** The member answering now. */
  working?: string;
}) {
  if (hasMark(group))
    return <ChosenMark mark={group} size={size} testId="group" />;
  if (!group.members.length)
    return <AgentAvatar seed={group.id} tone="color" size={size as 36} />;
  return (
    <AgentAvatarGroup
      size={size}
      agents={group.members.map((m) => ({
        id: m.id,
        color: ink(m),
        state: m.id === working ? "working" : undefined,
      }))}
      lead={group.lead}
    />
  );
}
