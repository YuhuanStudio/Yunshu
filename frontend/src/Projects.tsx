import { Suspense, useEffect, useRef, useState, type MouseEvent } from "react";
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
  ContextMenu,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
  EmptyState,
  IconButton,
  SearchInput,
  Segmented,
} from "@yuhuanowo/yunui";
import {
  DashboardPage,
  GroupLabel,
  PageHeader,
  RowList,
} from "@yuhuanowo/yunui/patterns";
import { Ellipsis, Folder, GitBranch, History, Pin, Plus } from "lucide-react";
import { lazyPart } from "./lazy-page.ts";
import { t, useLocale } from "./i18n/index.ts";
import { chatProjects, useChatNames, type ChatName } from "./chat-notes.ts";
import { groupStore } from "./group-store.ts";
import { useLocalStore } from "./local-store.ts";
import {
  newProjectChat,
  showProject,
  showProjects,
  useProjectId,
} from "./project-actions.ts";
import {
  addProject,
  chatsIn,
  sortProjects,
  unfiledFolders,
  updateProject,
  useProjects,
  type Project,
} from "./project-store.ts";
import ProjectDetail from "./ProjectDetail.tsx";
import ProjectMenu from "./ProjectMenu.tsx";
import { ProjectChats } from "./ProjectChats.tsx";
import { ago } from "./project-time.ts";
import { useRouteAction } from "./useRouteAction.ts";

const ProjectDialog = lazyPart(() => import("./ProjectDialog.tsx"));

/** From this many projects on there is a box to search them. */
const SEARCH_FROM = 6;

function ProjectCard({
  project,
  chats,
  onEdit,
}: {
  project: Project;
  chats: readonly ChatName[];
  onEdit: () => void;
}) {
  const locale = useLocale();
  const menu = <ProjectMenu project={project} onEdit={onEdit} />;
  return (
    <ContextMenu menu={menu}>
      <Card
        hover
        className="relative flex min-w-0 flex-col"
        data-testid="project-card"
      >
        <CardHeader>
          <div className="flex items-start gap-2">
            <CardTitle className="min-w-0 flex-1 [overflow-wrap:anywhere]">
              <button
                type="button"
                data-testid="project-open"
                className="text-left after:absolute after:inset-0 after:rounded-[inherit] focus-visible:underline"
                onClick={() => showProject(project.id)}
              >
                {project.name}
              </button>
            </CardTitle>
            {project.pinned && (
              <IconButton
                size="sm"
                className="relative -mt-1 -mr-2"
                data-testid="project-card-pin"
                label={t("projects.unpin")}
                aria-pressed
                icon={<Pin />}
                onClick={() => updateProject(project.id, { pinned: false })}
              />
            )}
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <IconButton
                  size="sm"
                  className="relative -mt-1 -mr-1"
                  label={t("projects.more")}
                  icon={<Ellipsis />}
                  onClick={(e: MouseEvent) => e.stopPropagation()}
                />
              </DropdownMenuTrigger>
              <DropdownMenuContent align="start">{menu}</DropdownMenuContent>
            </DropdownMenu>
          </div>
          {project.description && (
            <CardDescription className="line-clamp-2 [overflow-wrap:anywhere]">
              {project.description}
            </CardDescription>
          )}
          {(project.path || project.branch) && (
            <span
              className="flex min-w-0 items-center gap-2 text-2xs text-muted-foreground"
              title={project.path}
            >
              {project.path && (
                <span className="min-w-0 truncate font-mono">
                  {project.path}
                </span>
              )}
              {project.branch && (
                <span className="flex min-w-0 shrink-[2] items-center gap-1">
                  <GitBranch
                    size={12}
                    aria-label={t("projects.branch")}
                    className="shrink-0"
                  />
                  <span className="truncate">{project.branch}</span>
                </span>
              )}
            </span>
          )}
        </CardHeader>
        <CardContent className="relative flex-1">
          {chats.length ? (
            <div className="-mx-4">
              <ProjectChats chats={chats.slice(0, 3)} locale={locale} />
            </div>
          ) : (
            <p className="m-0 text-xs text-muted-foreground">
              {t("projects.noChats")}
            </p>
          )}
        </CardContent>
        <CardFooter className="justify-between">
          <span className="min-w-0 truncate text-2xs text-muted-foreground">
            {chats.length
              ? t("projects.chatCount", { count: chats.length })
              : ago(project.used, locale)}
          </span>
          <Button
            variant="ghost"
            size="sm"
            className="relative -mr-3"
            data-testid="project-new-chat"
            onClick={() => newProjectChat(project.id)}
          >
            <Plus size={14} />
            {t("projects.newChat")}
          </Button>
        </CardFooter>
      </Card>
    </ContextMenu>
  );
}

/** Projects: the list, or one project (`?id=`). Kept in this browser. */
export default function Projects() {
  const locale = useLocale();
  const projects = useProjects();
  const names = useChatNames();
  const placed = useLocalStore(chatProjects);
  const groups = useLocalStore(groupStore);
  const id = useProjectId();
  const [sort, setSort] = useState<"recent" | "name">("recent");
  const [query, setQuery] = useState("");
  /** The dialog: a new project, or the id being edited. */
  const [form, setForm] = useState<{ id?: string; path?: string } | null>(null);
  // the sidebar's "+" and its menu's "edit"
  useRouteAction("projects", (action, q) => {
    if (action === "new") setForm({});
    if (action === "edit") setForm({ id: q.get("id") ?? undefined });
  });
  // a project opened from far down the list starts at its top
  const top = useRef<HTMLDivElement>(null);
  const shown = useRef(id);
  useEffect(() => {
    if (shown.current === id) return;
    shown.current = id;
    top.current?.closest("main")?.scrollTo({ top: 0 });
    window.scrollTo({ top: 0 });
  }, [id]);

  const current = projects.find((p) => p.id === id);
  const edited = projects.find((p) => p.id === form?.id);
  const searching = projects.length >= SEARCH_FROM;
  const words = searching ? query.trim().toLocaleLowerCase(locale) : "";
  const recent = words ? [] : unfiledFolders(groups, projects);
  const list = sortProjects(projects, sort, locale).filter((p) =>
    `${p.name}\n${p.description}\n${p.path}`
      .toLocaleLowerCase(locale)
      .includes(words),
  );
  const add = (
    <Button data-testid="project-add" onClick={() => setForm({})}>
      <Plus size={14} />
      {t("work.projects.new")}
    </Button>
  );
  return (
    <DashboardPage className="text-left" data-testid="projects">
      <div ref={top} className="flex flex-col gap-5">
        {current ? (
          <ProjectDetail
            project={current}
            chats={chatsIn(current.id, names, placed)}
            onEdit={() => setForm({ id: current.id })}
          />
        ) : id ? (
          <EmptyState
            icon={<Folder />}
            title={t("projects.missing")}
            description={t("projects.missingHelp")}
            action={
              <Button variant="secondary" onClick={showProjects}>
                {t("projects.back")}
              </Button>
            }
          />
        ) : (
          <>
            <PageHeader
              title={t("shell.page.projects")}
              actions={
                <>
                  {projects.length > 1 && (
                    <Segmented
                      aria-label={t("work.projects.sort")}
                      value={sort}
                      options={[
                        { value: "recent", label: t("work.projects.recent") },
                        { value: "name", label: t("work.projects.name") },
                      ]}
                      onChange={(v) => setSort(v as "recent" | "name")}
                    />
                  )}
                  {add}
                </>
              }
            />
            {searching && (
              <div data-testid="project-search">
                <SearchInput
                  value={query}
                  onChange={setQuery}
                  placeholder={t("projects.search")}
                  aria-label={t("projects.search")}
                  clearLabel={t("projects.clearSearch")}
                />
              </div>
            )}
            {projects.length === 0 ? (
              <EmptyState
                icon={<Folder />}
                title={t("work.projects.empty")}
                description={t("projects.emptyHelp")}
              />
            ) : list.length === 0 ? (
              <EmptyState
                size="inline"
                title={t("projects.noMatch", { query: query.trim() })}
                action={
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => setQuery("")}
                  >
                    {t("projects.clearSearch")}
                  </Button>
                }
              />
            ) : (
              <div className="grid grid-cols-[repeat(auto-fill,minmax(min(17rem,100%),1fr))] gap-3">
                {list.map((p) => (
                  <ProjectCard
                    key={p.id}
                    project={p}
                    chats={chatsIn(p.id, names, placed)}
                    onEdit={() => setForm({ id: p.id })}
                  />
                ))}
              </div>
            )}
            {recent.length > 0 && (
              <section>
                <GroupLabel title={t("projects.recentFolders")} />
                <RowList aria-label={t("projects.recentFolders")}>
                  {recent.map((r) => (
                    <div
                      key={r.path}
                      className="flex min-h-11 items-center gap-3 px-3 py-2"
                      data-testid="project-recent"
                    >
                      <History
                        size={16}
                        aria-hidden
                        className="shrink-0 text-muted-foreground"
                      />
                      <div className="min-w-0 flex-1" title={r.path}>
                        <div className="truncate text-ui font-medium">
                          {r.name}
                        </div>
                        <div className="truncate text-2xs text-muted-foreground">
                          {r.path} · {r.by}
                        </div>
                      </div>
                      <Button
                        variant="secondary"
                        size="sm"
                        onClick={() => setForm({ path: r.path })}
                      >
                        {t("projects.addFolder")}
                      </Button>
                    </div>
                  ))}
                </RowList>
              </section>
            )}
          </>
        )}
      </div>
      {form && (!form.id || edited) && (
        <Suspense fallback={null}>
          <ProjectDialog
            project={edited}
            onClose={() => setForm(null)}
            onSave={(fields) => {
              setForm(null);
              if (edited) updateProject(edited.id, fields);
              else showProject(addProject(fields));
            }}
          />
        </Suspense>
      )}
    </DashboardPage>
  );
}
