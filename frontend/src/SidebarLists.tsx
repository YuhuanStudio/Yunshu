import { Suspense, useEffect, useLayoutEffect, useState } from "react";
import {
  Button,
  ContextMenu,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
  EmptyState,
  IconButton,
  NavItem,
  toast,
} from "@yuhuanowo/yunui";
import {
  IconTile,
  SidebarSection,
  SidebarSelectBar,
} from "@yuhuanowo/yunui/patterns";
import {
  AudioLines,
  ChevronDown,
  ChevronRight,
  Ellipsis,
  FileText,
  Folder,
  FolderOpen,
  ImageIcon,
  ListChecks,
  Mic,
  Plus,
  Trash2,
  Video,
  type LucideIcon,
} from "lucide-react";
import { t, tr, useLocale } from "./i18n/index.ts";
import {
  chatNames,
  chatProjects,
  chooseChats,
  datedChats,
  useChatActions,
  useChatNames,
  useChosenChats,
  useOpenChat,
  useRunningChat,
  type ChatName,
} from "./chat-notes.ts";
import { lazyPart } from "./lazy-page";
import { readStoredLibrary } from "./library-store.ts";
import { useLocalStore } from "./local-store.ts";
import { useProjectId } from "./project-actions.ts";
import {
  sortProjects,
  toggleUnfolded,
  useProjects,
  useUnfolded,
  type Project,
} from "./project-store.ts";
import ProjectMenu from "./ProjectMenu.tsx";
import { routeHref, type Page } from "./route.ts";
import {
  ChatMenu,
  ChatMore,
  ChatRows,
  SelectAll,
  type RowTools,
} from "./SidebarRows";
import { studioHistory, type StudioEntry } from "./studio/studio-history.ts";

const ChatRename = lazyPart(() => import("./ChatRename"));
const ICONS: Record<string, LucideIcon> = {
  image: ImageIcon,
  video: Video,
  speech: AudioLines,
  transcribe: Mic,
};

const PREVIEW = 5;

/** A project's row: it folds open over its conversations. */
function ProjectRow({
  project,
  chats,
  tools,
  current,
  open,
  onNavigate,
}: {
  project: Project;
  chats: readonly ChatName[];
  tools: RowTools;
  current: boolean;
  open: boolean;
  onNavigate: () => void;
}) {
  const [all, setAll] = useState(false);
  // the open conversation is listed, however old
  const shown = all
    ? chats
    : chats.filter((c, i) => i < PREVIEW || c.id === tools.active);
  const menu = (
    <ProjectMenu
      project={project}
      onGo={onNavigate}
      onEdit={() => {
        location.hash = routeHref("projects", {
          id: project.id,
          action: "edit",
        });
        onNavigate();
      }}
    />
  );
  return (
    <ContextMenu
      menu={(target) => {
        const id = (target as Element).closest?.("[data-chat]");
        const chat = chats.find((c) => c.id === id?.getAttribute("data-chat"));
        return chat ? <ChatMenu chat={chat} tools={tools} /> : menu;
      }}
    >
      <div data-testid="sidebar-project" data-context-row="">
        <NavItem
          label={project.name}
          title={project.path || undefined}
          icon={
            open ? (
              <FolderOpen size={14} className="shrink-0" />
            ) : (
              <Folder size={14} className="shrink-0" />
            )
          }
          chevron={
            chats.length && !tools.chosen ? (
              <span className="text-2xs font-normal tabular-nums text-muted-foreground">
                {chats.length}
              </span>
            ) : undefined
          }
          active={current && !open}
          running={!open && chats.some((c) => c.id === tools.running)}
          runningLabel={t("work.side.running")}
          items={
            tools.chosen
              ? []
              : shown.map((c) => ({
                  key: c.id,
                  label: (
                    <span data-chat={c.id}>
                      {c.title || t("shell.nav.newChat")}
                    </span>
                  ),
                  depth: 1,
                  active: c.id === tools.active,
                  running: c.id === tools.running,
                  runningLabel: t("work.side.running"),
                  onClick: () => tools.open(c.id),
                  action: <ChatMore chat={c} tools={tools} />,
                }))
          }
          itemsFooter={
            <div className="flex flex-col gap-0.5 pt-0.5">
              {tools.chosen && <ChatRows chats={shown} tools={tools} />}
              {!chats.length && (
                <div className="pl-11">
                  <EmptyState size="line" title={t("projects.noChats")} />
                </div>
              )}
              {chats.length > PREVIEW && (
                <Button
                  variant="ghost"
                  size="xs"
                  className="ml-7 self-start"
                  onClick={() => setAll(!all)}
                >
                  {all
                    ? t("work.side.showLess")
                    : t("work.side.showAll", { n: chats.length })}
                  {all ? (
                    <ChevronDown size={12} className="rotate-180" />
                  ) : (
                    <ChevronRight size={12} />
                  )}
                </Button>
              )}
            </div>
          }
          open={open}
          onOpenChange={() => toggleUnfolded(project.id)}
          hiddenLabel={(n) => t("work.side.hidden", { n })}
          action={
            tools.chosen ? (
              <SelectAll chats={chats} tools={tools} />
            ) : (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <IconButton
                    size="sm"
                    label={t("projects.more")}
                    icon={<Ellipsis />}
                  />
                </DropdownMenuTrigger>
                <DropdownMenuContent align="start">{menu}</DropdownMenuContent>
              </DropdownMenu>
            )
          }
        />
      </div>
    </ContextMenu>
  );
}

/** A creation: its picture when it is one. */
function WorkMark({ work }: { work: StudioEntry }) {
  const [src, setSrc] = useState<string>();
  const picture = work.kind === "image" ? work.blob : null;
  useEffect(() => {
    if (!picture) return;
    const url = URL.createObjectURL(picture);
    setSrc(url);
    return () => URL.revokeObjectURL(url);
  }, [picture]);
  const Icon = ICONS[work.kind] ?? FileText;
  return (
    <IconTile size={22}>
      {src ? (
        <img
          src={src}
          alt=""
          className="size-full rounded-[inherit] object-cover"
        />
      ) : (
        <Icon />
      )}
    </IconTile>
  );
}
const WORKS = 30;

/** The sidebar under the places holds one kind of thing: the conversations, the projects with theirs, or what was made. */
export default function SidebarLists({
  place,
  onProject,
  visit,
  baseUrl,
  onNavigate,
}: {
  /** Where you are: its own list is shown. */
  place: Page;
  /** The open conversation came to belong to a project, or to none. */
  onProject: (open: boolean) => void;
  /** Changes when the page does: what was just made in the Studio shows up on the way out. */
  visit: string;
  baseUrl: string;
  onNavigate: () => void;
}) {
  const locale = useLocale();
  const projects = useProjects();
  const unfolded = useUnfolded();
  const names = useChatNames();
  const placed = useLocalStore(chatProjects);
  const currentProject = useProjectId();
  const actions = useChatActions();
  const chosen = useChosenChats();
  const [renaming, setRenaming] = useState<ChatName | null>(null);
  // until the chat page has been open, the names come from where it keeps them
  useEffect(() => {
    if (actions) return;
    let live = true;
    readStoredLibrary(baseUrl).then(
      (found) => live && chatNames.set(found?.history ?? []),
      () => {},
    );
    return () => {
      live = false;
    };
  }, [baseUrl, actions]);
  // choosing is for the list on screen
  useEffect(() => () => chooseChats(null), [place]);
  // Esc ends the choosing
  useEffect(() => {
    if (!chosen) return;
    const onKey = (e: KeyboardEvent) => {
      if (
        e.key === "Escape" &&
        !e.defaultPrevented &&
        !document.querySelector("[role=dialog], [role=menu]")
      )
        chooseChats(null);
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [chosen]);
  const tools: RowTools = {
    actions,
    chosen,
    projects,
    placed,
    active: useOpenChat(),
    running: useRunningChat(),
    rename: setRenaming,
    open: (id) => {
      if (actions) actions.open(id);
      else
        location.hash = routeHref("playground", { action: "open", chat: id });
      onNavigate();
    },
  };
  const homeOf = (c: ChatName) =>
    projects.find((p) => p.id === placed[c.id])?.id;
  const inProject = projects.some(
    (p) => !!tools.active && p.id === placed[tools.active],
  );
  useLayoutEffect(
    () => onProject(inProject),
    [inProject, tools.active, onProject],
  );
  // a project's conversations stand in the project, pinned or not
  const own = names.filter((c) => !homeOf(c));
  const pinned = own.filter((c) => c.pinned);
  const loose = own.filter((c) => !c.pinned);
  const [works, setWorks] = useState<StudioEntry[]>([]);
  const studio = place === "studio";
  useEffect(() => {
    if (!studio) return;
    let live = true;
    const read = () =>
      void studioHistory()
        .list()
        .then(
          (all) => live && setWorks(all.slice(0, WORKS)),
          () => {},
        );
    read();
    // what is made or deleted on the page shows here at once
    const stop = studioHistory().subscribe(read);
    return () => {
      live = false;
      stop();
    };
  }, [studio, visit]);
  const choose = !chosen && actions && (
    <IconButton
      size="sm"
      label={t("work.side.pickChats")}
      icon={<ListChecks />}
      data-testid="sidebar-select"
      onClick={() => chooseChats(new Set())}
    />
  );
  const runs = datedChats(loose);
  const projectList = (
    <SidebarSection
      title={t("work.side.projects")}
      empty={t("work.side.noProjects")}
      action={
        <>
          {names.length > own.length && choose}
          <IconButton
            size="sm"
            label={t("work.side.addProject")}
            icon={<Plus />}
            onClick={() => {
              location.hash = "#/projects?action=new";
              onNavigate();
            }}
          />
        </>
      }
    >
      {sortProjects(projects, "recent", locale).map((p) => (
        <ProjectRow
          key={p.id}
          project={p}
          chats={names
            .filter((c) => homeOf(c) === p.id)
            .sort(
              (a, b) => Number(!!b.pinned) - Number(!!a.pinned) || b.at - a.at,
            )}
          tools={tools}
          current={currentProject === p.id}
          open={unfolded.includes(p.id)}
          onNavigate={onNavigate}
        />
      ))}
    </SidebarSection>
  );
  const chatList = (
    <>
      {pinned.length > 0 && (
        <div data-testid="sidebar-pinned">
          <SidebarSection
            title={t("work.side.pinned")}
            action={chosen && <SelectAll chats={pinned} tools={tools} />}
          >
            <ChatRows chats={pinned} tools={tools} />
          </SidebarSection>
        </div>
      )}
      <div data-testid="history-list">
        {runs.map((g, i) => (
          <SidebarSection
            key={g.span}
            // i18n-keys: work.side.
            title={tr(`work.side.${g.span}`)}
            action={
              chosen ? (
                <SelectAll chats={g.rows} tools={tools} />
              ) : (
                i === 0 && choose
              )
            }
          >
            <ChatRows chats={g.rows} tools={tools} />
          </SidebarSection>
        ))}
        {!runs.length && (
          <SidebarSection
            title={t("work.side.chats")}
            action={pinned.length > 0 && choose}
            empty={pinned.length ? undefined : t("work.side.noChats")}
          />
        )}
      </div>
    </>
  );
  const workRuns = datedChats(works.map((w) => ({ at: w.createdAt, work: w })));
  const workList = (
    <div data-testid="sidebar-works">
      {workRuns.map((g, i) => (
        <SidebarSection
          key={g.span}
          // i18n-keys: work.side.
          title={tr(`work.side.${g.span}`)}
          action={
            i === 0 && (
              <Button
                variant="ghost"
                size="xs"
                onClick={() => {
                  location.hash = "#/studio/works";
                  onNavigate();
                }}
              >
                {t("work.side.allWorks")}
              </Button>
            )
          }
        >
          {g.rows.map(({ work: w }) => (
            <NavItem
              key={w.id}
              href={`/studio/works?open=${encodeURIComponent(w.id)}`}
              icon={<WorkMark work={w} />}
              label={w.title}
              title={w.title}
              onClick={onNavigate}
              action={
                <IconButton
                  size="sm"
                  label={t("work.side.delete")}
                  icon={<Trash2 />}
                  onClick={() => {
                    void studioHistory().remove(w.id);
                    toast.info(
                      t("work.side.workDeleted", { name: w.title }),
                      undefined,
                      {
                        action: {
                          label: t("work.side.undo"),
                          onClick: () => void studioHistory().put(w),
                        },
                      },
                    );
                  }}
                />
              }
            />
          ))}
        </SidebarSection>
      ))}
      {!works.length && (
        <SidebarSection
          title={t("work.side.works")}
          empty={t("work.side.noWorks")}
        />
      )}
    </div>
  );
  // pin, rename, export and the like are the chat page's: it is brought in when someone reaches for the list
  const reach = actions
    ? undefined
    : () => dispatchEvent(new Event("yunshu-chat-wanted"));
  return (
    <div
      className="flex h-full min-h-0 flex-col"
      onPointerEnter={reach}
      onFocus={reach}
    >
      <div className="min-h-0 flex-1 overflow-y-auto pb-2">
        {place === "projects" ? projectList : studio ? workList : chatList}
      </div>
      {chosen && (
        <div className="shrink-0 border-t border-hairline py-2">
          <SidebarSelectBar
            count={chosen.size}
            onDone={() => chooseChats(null)}
            onDelete={
              actions
                ? () => {
                    actions.remove([...chosen]);
                    chooseChats(null);
                  }
                : undefined
            }
            labels={{
              selected: (n) => t("work.side.selected", { n }),
              delete: t("work.side.delete"),
              done: t("work.side.done"),
              bar: t("work.side.pickChats"),
            }}
          />
        </div>
      )}
      {renaming && actions && (
        <Suspense fallback={null}>
          <ChatRename
            chat={renaming}
            onClose={() => setRenaming(null)}
            onSave={(title) => actions.rename(renaming.id, title)}
          />
        </Suspense>
      )}
    </div>
  );
}
