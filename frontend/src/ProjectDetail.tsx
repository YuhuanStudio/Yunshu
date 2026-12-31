import { useState } from "react";
import {
  Button,
  Card,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
  EmptyState,
  IconButton,
  Textarea,
} from "@yuhuanowo/yunui";
import { ChatComposer } from "@yuhuanowo/yunui/chat";
import {
  GroupLabel,
  PageHeader,
  SessionItem,
  SettingsGroup,
} from "@yuhuanowo/yunui/patterns";
import {
  ArrowLeft,
  Ellipsis,
  GitBranch,
  Pin,
  SquarePen,
  Users,
} from "lucide-react";
import { composerLabels } from "./composer-labels.ts";
import { t, useLocale } from "./i18n/index.ts";
import type { ChatName } from "./chat-notes.ts";
import { ProjectChats } from "./ProjectChats.tsx";
import { newProjectChat, showProjects } from "./project-actions.ts";
import { updateProject, type Project } from "./project-store.ts";
import ProjectMenu from "./ProjectMenu.tsx";
import { groupStore, touchedAt } from "./group-store.ts";
import { useLocalStore } from "./local-store.ts";
import { ago } from "./project-time.ts";
import { routeHref } from "./route.ts";

function Instructions({ project }: { project: Project }) {
  const [draft, setDraft] = useState<string | null>(null);
  const editing = draft !== null;
  return (
    <div data-testid="project-instructions">
      <SettingsGroup
        title={t("projects.instructions")}
        action={
          editing ? undefined : (
            <Button
              variant="ghost"
              size="xs"
              onClick={() => setDraft(project.instructions)}
            >
              {t("projects.edit")}
            </Button>
          )
        }
        footer={t("projects.instructionsNote")}
      >
        {editing ? (
          <div className="flex flex-col gap-2 py-3">
            <Textarea
              autoFocus
              rows={8}
              maxLength={8000}
              aria-label={t("projects.instructions")}
              placeholder={t("projects.instructionsPlaceholder")}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
            />
            <div className="flex justify-end gap-2">
              <Button variant="ghost" size="sm" onClick={() => setDraft(null)}>
                {t("work.cancel")}
              </Button>
              <Button
                size="sm"
                onClick={() => {
                  updateProject(project.id, { instructions: draft.trim() });
                  setDraft(null);
                }}
              >
                {t("projects.save")}
              </Button>
            </div>
          </div>
        ) : (
          <p
            className={`m-0 py-3 text-ui whitespace-pre-wrap [overflow-wrap:anywhere] select-text ${project.instructions ? "line-clamp-[12]" : "text-muted-foreground"}`}
          >
            {project.instructions || t("projects.noInstructions")}
          </p>
        )}
      </SettingsGroup>
    </div>
  );
}

/** How many conversations show before "show all". */
const PREVIEW = 10;

/** One project: what it is, where its conversations will be, and its instructions. */
export default function ProjectDetail({
  project,
  chats,
  onEdit,
}: {
  project: Project;
  chats: readonly ChatName[];
  onEdit: () => void;
}) {
  const locale = useLocale();
  const [text, setText] = useState("");
  const [all, setAll] = useState(false);
  const path = project.path.trim();
  const rooms = useLocalStore(groupStore).filter(
    (g) => path && g.folder.trim() === path,
  );
  return (
    <div className="@container flex flex-col gap-5">
      <Button
        variant="ghost"
        size="sm"
        className="self-start -ml-3"
        data-testid="project-back"
        onClick={showProjects}
      >
        <ArrowLeft size={14} />
        {t("projects.back")}
      </Button>
      <div className="flex flex-col gap-2 [overflow-wrap:anywhere]">
        <PageHeader
          title={project.name}
          description={project.description || undefined}
          actions={
            <>
              <IconButton
                label={project.pinned ? t("projects.unpin") : t("projects.pin")}
                pressed={project.pinned}
                data-testid="project-pin"
                icon={<Pin />}
                onClick={() =>
                  updateProject(project.id, { pinned: !project.pinned })
                }
              />
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <IconButton
                    label={t("projects.more")}
                    data-testid="project-more"
                    icon={<Ellipsis />}
                  />
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end">
                  <ProjectMenu project={project} onEdit={onEdit} onPage />
                </DropdownMenuContent>
              </DropdownMenu>
            </>
          }
        />
        {(project.path || project.branch) && (
          <span
            className="flex min-w-0 items-center gap-2 text-2xs text-muted-foreground"
            title={project.path}
          >
            {project.path && (
              <span className="min-w-0 truncate font-mono">{project.path}</span>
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
      </div>
      <div className="grid grid-cols-1 items-start gap-5 @3xl:grid-cols-[minmax(0,1fr)_17rem]">
        <div className="flex min-w-0 flex-col gap-5">
          <div className="relative z-[2] flex min-w-0 flex-col gap-2">
            <ChatComposer
              value={text}
              onChange={setText}
              onSend={() => newProjectChat(project.id, text.trim())}
              minRows={1}
              placeholder={t("projects.start")}
              labels={{
                ...composerLabels(),
                prompt: t("projects.start"),
                send: t("groups.send"),
              }}
            />
            <div className="flex flex-wrap items-center gap-x-2">
              <p className="m-0 min-w-0 flex-1 px-1 text-xs text-muted-foreground">
                {t("projects.startNote")}
              </p>
              <Button
                variant="ghost"
                size="sm"
                data-testid="project-start"
                onClick={() => newProjectChat(project.id)}
              >
                <SquarePen size={14} />
                {t("projects.newChat")}
              </Button>
            </div>
          </div>
          <section>
            <GroupLabel
              title={
                chats.length ? (
                  <span>
                    {t("projects.chats")}{" "}
                    <span className="tabular-nums">{chats.length}</span>
                  </span>
                ) : (
                  t("projects.chats")
                )
              }
            />
            <Card>
              {chats.length ? (
                <ProjectChats
                  chats={all ? chats : chats.slice(0, PREVIEW)}
                  locale={locale}
                />
              ) : (
                <EmptyState
                  size="line"
                  className="justify-center py-6"
                  title={t("projects.noChats")}
                />
              )}
            </Card>
            {chats.length > PREVIEW && (
              <Button
                variant="ghost"
                size="sm"
                className="mt-1"
                onClick={() => setAll(!all)}
              >
                {all
                  ? t("projects.showLess")
                  : t("projects.showAll", { count: chats.length })}
              </Button>
            )}
          </section>
          {rooms.length > 0 && (
            <section data-testid="project-groups">
              <GroupLabel title={t("projects.groups")} />
              <Card>
                {rooms.map((g) => (
                  <SessionItem
                    key={g.id}
                    variant="row"
                    icon={<Users size={14} />}
                    name={
                      <button
                        type="button"
                        className="block w-full truncate text-left after:absolute after:inset-0 focus-visible:underline"
                        onClick={() => {
                          location.hash = routeHref("groups", {
                            action: "open",
                            id: g.id,
                          });
                        }}
                      >
                        {g.name}
                      </button>
                    }
                    time={ago(touchedAt(g), locale)}
                  />
                ))}
              </Card>
            </section>
          )}
        </div>
        <aside className="flex min-w-0 flex-col gap-5">
          <Instructions key={project.id} project={project} />
        </aside>
      </div>
    </div>
  );
}
