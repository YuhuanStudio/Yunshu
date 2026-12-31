import { createPortal } from "react-dom";
import { Suspense, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Button, EmptyState, PageLoader, Sheet } from "@yuhuanowo/yunui";
import { Plus, Users } from "lucide-react";
import { loadPlaygroundMessages, t, useLocale } from "./i18n/index.ts";
import { GroupCreate } from "./GroupCreate.tsx";
import { GroupList } from "./GroupList.tsx";
import { lazyPart } from "./lazy-page.ts";
import { groupStore, touchedAt, type GroupMember } from "./group-store.ts";
import { MemberDefault } from "./GroupModelPicker.tsx";
import { modelFor } from "./default-models.ts";
import { useModelCards } from "./model-takes.ts";
import { useLocalStore } from "./local-store.ts";
import type { Connection } from "./api.ts";
import { useRouteAction } from "./useRouteAction.ts";
import type { Model } from "./ui";

// the room is a whole chat workspace: fetched when one is open, so the list stands first
const GroupRoom = lazyPart(() =>
  import("./GroupRoom.tsx").then((m) => ({ default: m.GroupRoom })),
);
const GroupRail = lazyPart(() =>
  import("./GroupRail.tsx").then((m) => ({ default: m.GroupRail })),
);

/** The room the page has, which the sidebar and side panels take from the window. */
function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const node = ref.current!;
    setWidth(node.clientWidth);
    const seen = new ResizeObserver(() => setWidth(node.clientWidth));
    seen.observe(node);
    return () => seen.disconnect();
  }, []);
  return [ref, width] as const;
}

/** Groups: several models in one room. Groups and what is said in them are kept in this browser; the engine's models answer. */
export default function Groups({
  connection,
  models = [],
  slot,
  drawer,
  onNavigate,
}: {
  connection: Connection;
  /** The sidebar, where the groups are listed while it stands open beside the page. */
  slot?: HTMLElement | null;
  /** The open drawer of a narrow screen: the same list, beside the one the page keeps. */
  drawer?: HTMLElement | null;
  onNavigate?: () => void;
  /** The engine's models, for each member's model choice. */
  models?: readonly Model[];
}) {
  useLocale();
  // model lists, connectors and tool calls say words of the chat page, which may not have been opened
  const [, worded] = useState(false);
  useEffect(() => void loadPlaygroundMessages().then(() => worded(true)), []);
  const groups = useLocalStore(groupStore);
  const cards = useModelCards(connection, models);
  const memberDefault = (kind?: "chat" | "image") =>
    models?.length
      ? (modelFor(
          connection.baseUrl,
          kind === "image" ? "draw" : "chat",
          models,
          cards,
        ).model?.id ?? "")
      : "";
  // a member always names a model: one read without it is given the default
  useEffect(() => {
    const lacks = (m: GroupMember) => !m.model && !!memberDefault(m.kind);
    if (!cards.size || !groups.some((g) => g.members.some(lacks))) return;
    groupStore.set((all) =>
      all.map((g) => ({
        ...g,
        members: g.members.map((m) =>
          lacks(m) ? { ...m, model: memberDefault(m.kind) } : m,
        ),
      })),
    );
  }, [groups, models, cards]);
  const [picked, setPicked] = useState<string>();
  const [creating, setCreating] = useState(false);
  const [sheet, setSheet] = useState(false);
  const [panel, setPanel] = useState(true);
  const [root, width] = useWidth();
  // a project's page asks for one of its rooms
  useRouteAction("groups", (action, q) => {
    if (action === "open") setPicked(q.get("id") ?? undefined);
  });
  // 16rem of list, 18.75rem of panel, and a room that stays readable between them.
  const twoColumns = width >= 640;
  const threeColumns = width >= (slot ? 688 : 944);
  // With room for both, a room is always open; a phone shows the list until one is chosen.
  const group =
    groups.find((g) => g.id === picked) ??
    (twoColumns
      ? [...groups].sort((a, b) => touchedAt(b) - touchedAt(a))[0]
      : undefined);
  const open = (id?: string) => {
    setPicked(id);
    setSheet(false);
  };

  const list = (side = !!slot) => (
    <GroupList
      groups={groups}
      active={creating || !twoColumns ? undefined : group?.id}
      onOpen={(id) => {
        setCreating(false);
        open(id);
        onNavigate?.();
      }}
      onNew={() => {
        setCreating(true);
        onNavigate?.();
      }}
      side={side}
    />
  );
  let body;
  if (creating)
    body = (
      <GroupCreate
        models={models}
        onCancel={() => setCreating(false)}
        onCreate={(made) => {
          groupStore.set((all) => [...all, made]);
          setCreating(false);
          open(made.id);
        }}
      />
    );
  else if (!groups.length)
    body = (
      <EmptyState
        className="m-auto"
        icon={<Users />}
        title={t("work.groups.empty")}
        description={t("work.groups.emptyHelp")}
        action={
          <Button onClick={() => setCreating(true)}>
            <Plus size={14} />
            {t("work.groups.new")}
          </Button>
        }
      />
    );
  else {
    const room = group && (
      <Suspense
        fallback={
          <div className="min-w-0 flex-1">
            <PageLoader title={t("groups.loading")} />
          </div>
        }
      >
        <GroupRoom
          key={group.id}
          group={group}
          connection={connection}
          models={models}
          panelOpen={threeColumns ? panel : sheet}
          onPanel={() => (threeColumns ? setPanel(!panel) : setSheet(true))}
          onBack={twoColumns ? undefined : () => open(undefined)}
        />
      </Suspense>
    );
    body = twoColumns ? (
      <>
        {!slot && (
          <div className="w-64 shrink-0 border-r border-border">{list()}</div>
        )}
        {room}
        {group && threeColumns && panel && (
          <aside className="w-[18.75rem] shrink-0 overflow-y-auto border-l border-border">
            <Suspense fallback={null}>
              <GroupRail key={group.id} group={group} models={models} />
            </Suspense>
          </aside>
        )}
      </>
    ) : (
      (room ?? <div className="min-w-0 flex-1">{list()}</div>)
    );
  }
  return (
    <MemberDefault.Provider value={memberDefault}>
      <div
        ref={root}
        className="flex min-h-0 min-w-0 flex-1 text-left"
        data-testid="groups"
      >
        {slot && createPortal(list(), slot)}
        {drawer && createPortal(list(true), drawer)}
        {body}
        {group && !threeColumns && !creating && (
          <Sheet
            open={sheet}
            onClose={() => setSheet(false)}
            title={t("work.groups.settings")}
            closeLabel={t("groups.close")}
          >
            <Suspense fallback={null}>
              <GroupRail
                key={group.id}
                group={group}
                models={models}
                className="p-0"
              />
            </Suspense>
          </Sheet>
        )}
      </div>
    </MemberDefault.Provider>
  );
}
