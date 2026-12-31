import { Button } from "@yuhuanowo/yunui";
import type { AgentChatMessage } from "@yuhuanowo/yunui/ai";
import type { ReactNode } from "react";
import { getLocale, t } from "./i18n/index.ts";
import { MemberFace } from "./GroupFace.tsx";
import { roleOf, type Group } from "./group-store.ts";

const plain = (text: string) => <p className="m-0">{text}</p>;

/** The room's first words: the lead introduces it, from its real name and members. */
export function greeting(
  group: Group,
  faces: ReadonlyMap<string, ReactNode>,
  onMention: (name: string) => void,
): AgentChatMessage | undefined {
  const lead =
    group.members.find((m) => m.id === group.lead) ?? group.members[0];
  if (!lead) return undefined;
  const others = group.members.filter((m) => m !== lead);
  const values = {
    name: lead.name,
    group: group.name || t("work.groups.untitled"),
    role: lead.role || t("groups.lead"),
  };
  return {
    id: "greeting",
    role: "assistant",
    name: lead.name,
    avatar: faces.get(lead.id),
    badges: values.role !== lead.name && (
      <span className="text-muted-foreground">{values.role}</span>
    ),
    content: others.length
      ? t("groups.greet", {
          ...values,
          // a space stands between Chinese and Latin letters; the language's own list has none
          others: new Intl.ListFormat(getLocale())
            .format(others.map((m) => m.name))
            .replace(/([a-z0-9])(?=[\u3400-\u9fff])/gi, "$1 ")
            .replace(/([\u3400-\u9fff])(?=[a-z0-9])/gi, "$1 ")
            .replace(/([a-z0-9])$/i, getLocale() === "en" ? "$1" : "$1 "),
        })
      : t("groups.greet.alone", values),
    renderContent: plain,
    footer: others.length > 0 && (
      <div data-testid="group-greeting" className="flex flex-wrap gap-2">
        {others.map((m) => (
          <Button
            key={m.id}
            variant="outline"
            size="sm"

            aria-label={t("groups.greet.mention", { name: m.name })}
            onClick={() => onMention(m.name)}
          >
            <MemberFace member={m} size={20} />
            {m.name}
            {roleOf(m) && (
              <span className="font-normal text-muted-foreground">
                {m.role}
              </span>
            )}
          </Button>
        ))}
      </div>
    ),
  };
}
