import { Badge, EmptyState, IconButton, ListItem } from "@yuhuanowo/yunui";
import { SidebarSection } from "@yuhuanowo/yunui/patterns";
import { Plus } from "lucide-react";
import { useSyncExternalStore } from "react";
import { getLocale, t } from "./i18n/index.ts";
import { GroupFace } from "./GroupFace.tsx";
import { touchedAt, type Group } from "./group-store.ts";
import { talks } from "./group-talk-run.ts";

/** Today: the time; earlier: the day. */
const when = (at: number) => {
  const date = new Date(at);
  return date.toLocaleString(
    getLocale(),
    date.toDateString() === new Date().toDateString()
      ? { hour: "numeric", minute: "2-digit" }
      : { month: "numeric", day: "numeric" },
  );
};

/** The last thing said, or what the group is for. */
function preview(g: Group) {
  const said = (m: Group["messages"][number]) =>
    m.text || m.files?.map((f) => f.name).join(", ");
  const last = [...g.messages].reverse().find(said);
  if (last) {
    const text = said(last)!;
    const who = g.members.find((m) => m.id === last.from);
    if (who) return t("groups.said", { name: who.name, text });
    if (!last.from) return t("groups.youSaid", { text });
  }
  return g.about || t("groups.count", { count: g.members.length });
}

export function GroupList({
  groups,
  active,
  onOpen,
  onNew,
  side = false,
}: {
  groups: Group[];
  active?: string;
  onOpen: (id: string) => void;
  onNew: () => void;
  /** It stands in the sidebar, under a heading like the other lists there. */
  side?: boolean;
}) {
  // who is answering in which room, as one string so a list is not redrawn for every word
  const working = useSyncExternalStore(talks.subscribe, () =>
    Object.entries(talks.get())
      .flatMap(([room, talk]) =>
        talk.live ? [`${room}:${talk.live.from}`] : [],
      )
      .join(" "),
  );
  const speaker = new Map(
    working.split(" ").map((x) => x.split(":") as [string, string]),
  );
  const add = (
    <IconButton
      size="sm"
      data-testid="group-new"
      label={t("work.groups.new")}
      icon={<Plus />}
      onClick={onNew}
    />
  );
  const rows = groups.length ? (
    <ul
      className={`m-0 flex list-none flex-col gap-0.5 pb-2 ${side ? "p-0" : "min-h-0 flex-1 overflow-y-auto px-2"}`}
    >
      {[...groups]
        .sort((a, b) => touchedAt(b) - touchedAt(a))
        .map((g) => (
          <li key={g.id}>
            <ListItem
              data-lines="2"
              data-testid="group-row"
              aria-current={g.id === active ? "page" : undefined}
              className={g.id === active ? "active" : undefined}
              onClick={() => onOpen(g.id)}
            >
              <GroupFace group={g} working={speaker.get(g.id)} />
              <span className="flex min-w-0 flex-1 flex-col">
                <span className="flex min-w-0 items-baseline gap-2">
                  <span className="min-w-0 flex-1 truncate text-ui font-medium">
                    {g.name}
                  </span>
                  <span className="shrink-0 text-2xs text-muted-foreground">
                    {when(touchedAt(g))}
                  </span>
                </span>
                <span className="flex min-w-0 items-center gap-1 text-xs text-muted-foreground">
                  {speaker.has(g.id) ? (
                    <Badge variant="info" className="min-w-0 shrink">
                      <span className="truncate">
                        {t("groups.working", {
                          name:
                            g.members.find((m) => m.id === speaker.get(g.id))
                              ?.name ?? "",
                        })}
                      </span>
                    </Badge>
                  ) : (
                    <span className="min-w-0 truncate">{preview(g)}</span>
                  )}
                </span>
              </span>
            </ListItem>
          </li>
        ))}
    </ul>
  ) : null;
  return (
    <div className="flex h-full min-h-0 flex-col" data-testid="group-list">
      {side ? (
        <SidebarSection
          title={t("shell.page.groups")}
          action={add}
          empty={t("work.groups.empty")}
        >
          {rows}
        </SidebarSection>
      ) : (
        <>
          <div className="flex shrink-0 items-center gap-1 px-3 pt-4 pb-2">
            <h1 className="m-0 min-w-0 flex-1 truncate pl-2 text-base font-semibold">
              {t("shell.page.groups")}
            </h1>
            {add}
          </div>
          {rows ?? (
            <div className="px-5">
              <EmptyState size="line" title={t("work.groups.empty")} />
            </div>
          )}
        </>
      )}
    </div>
  );
}
