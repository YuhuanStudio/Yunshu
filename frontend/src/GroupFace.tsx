import { AgentAvatar, AgentAvatarGroup } from "@yuhuanowo/yunui/ai";
import { groupIcon } from "./group-icons.ts";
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
  if (group.picture?.startsWith("data:image/"))
    return (
      <img
        src={group.picture}
        alt=""
        draggable={false}
        data-testid="group-picture-face"
        className="shrink-0 rounded-xl object-cover"
        style={{ width: size, height: size }}
      />
    );
  const Icon = groupIcon(group.icon);
  if (Icon)
    return (
      <span
        aria-hidden
        data-testid="group-icon-face"
        className="flex shrink-0 items-center justify-center rounded-xl bg-muted-soft"
        style={{
          width: size,
          height: size,
          color: `var(--scheme-${group.color ?? "blue"}-600)`,
        }}
      >
        <Icon size={Math.round(size * 0.5)} />
      </span>
    );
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
