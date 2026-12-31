import { useSyncExternalStore } from "react";
import { confirm } from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";
import { deleteProject, touchProject, type Project } from "./project-store.ts";
import { parseRoute, routeHref } from "./route.ts";

const currentId = () => {
  const { page, query } = parseRoute(location.hash);
  return page === "projects" ? query.get("id") : null;
};
const watchHash = (fn: () => void) => {
  addEventListener("hashchange", fn);
  return () => removeEventListener("hashchange", fn);
};
/** The project whose page is open (`#/projects?id=...`). */
export const useProjectId = () => useSyncExternalStore(watchHash, currentId);

export const showProjects = () => {
  location.hash = routeHref("projects");
};
export const showProject = (id: string) => {
  touchProject(id);
  location.hash = routeHref("projects", { id });
};
/** Starts a conversation in the project, with its first words when they were typed on its page. */
export const newProjectChat = (id: string, prompt?: string) => {
  touchProject(id);
  location.hash = routeHref("playground", {
    action: "new",
    project: id,
    ...(prompt ? { prompt } : {}),
  });
};
export async function removeProject(project: Project) {
  const sure = await confirm({
    variant: "danger",
    title: t("projects.removeTitle", { name: project.name }),
    message: t("projects.removeHelp"),
    confirmText: t("projects.remove"),
    cancelText: t("work.cancel"),
  });
  if (!sure) return;
  const open = currentId() === project.id;
  deleteProject(project.id);
  if (open) showProjects();
}
