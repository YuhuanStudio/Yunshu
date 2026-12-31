import { localStore, useLocalStore } from "./local-store.ts";

/** A project as this browser keeps it. The folder is text the person typed: a page cannot pick one. */
export interface Project {
  id: string;
  name: string;
  description: string;
  path: string;
  instructions: string;
  pinned: boolean;
  created: number;
  used: number;
  /** The folder's git branch, when something has read it. */
  branch?: string;
}
export type ProjectFields = Pick<Project, "name" | "description" | "path">;

const isProject = (v: unknown): v is Project => {
  const p = v as Project;
  return (
    !!p &&
    typeof p.id === "string" &&
    typeof p.name === "string" &&
    typeof p.description === "string" &&
    typeof p.path === "string" &&
    typeof p.instructions === "string" &&
    typeof p.used === "number"
  );
};
const projects = localStore<Project[]>(
  "yunshu.console.projects",
  [],
  (v): v is Project[] => Array.isArray(v) && v.every(isProject),
);
/** The projects folded open in the sidebar. */
const unfolded = localStore<string[]>(
  "yunshu.console.projects.open",
  [],
  (v): v is string[] =>
    Array.isArray(v) && v.every((x) => typeof x === "string"),
);

export const useProjects = () => useLocalStore(projects);
export const useUnfolded = () => useLocalStore(unfolded);
export const toggleUnfolded = (id: string) =>
  unfolded.set((all) =>
    all.includes(id) ? all.filter((x) => x !== id) : [...all, id],
  );

export function addProject(fields: ProjectFields): string {
  const now = Date.now();
  // randomUUID needs a secure context, which a console opened over the LAN is not
  const id = now.toString(36) + Math.random().toString(36).slice(2, 8);
  projects.set((all) => [
    ...all,
    {
      ...fields,
      id,
      instructions: "",
      pinned: false,
      created: now,
      used: now,
    },
  ]);
  return id;
}
export const updateProject = (id: string, patch: Partial<Project>) =>
  projects.set((all) => all.map((p) => (p.id === id ? { ...p, ...patch } : p)));
/** Opening a project or starting a conversation from it is what "recent" sorts by. */
export const touchProject = (id: string) =>
  updateProject(id, { used: Date.now() });
export const deleteProject = (id: string) => {
  projects.set((all) => all.filter((p) => p.id !== id));
  unfolded.set((all) => all.filter((x) => x !== id));
};

/** Folders already given to projects, most recently used first; those holding what is typed. */
export function recentFolders(
  all: readonly Project[],
  typed = "",
  limit = 4,
): string[] {
  const want = typed.trim().toLowerCase();
  const paths = [...all]
    .sort((a, b) => b.used - a.used)
    .map((p) => p.path.trim())
    .filter(
      (path) =>
        path &&
        path.toLowerCase() !== want &&
        path.toLowerCase().includes(want),
    );
  return [...new Set(paths)].slice(0, limit);
}

/** A project's conversations by name, newest first. */
export const chatsIn = <T extends { id: string; at: number }>(
  project: string,
  chats: readonly T[],
  placed: Readonly<Record<string, string>>,
): T[] =>
  chats.filter((c) => placed[c.id] === project).sort((a, b) => b.at - a.at);

/** Folders something works in that no project has yet, and who uses each. */
export function unfiledFolders(
  groups: readonly { name: string; folder: string }[],
  projects: readonly Pick<Project, "path">[],
  limit = 6,
): { path: string; name: string; by: string }[] {
  const have = new Set(projects.map((p) => p.path.trim()));
  const found = new Map<string, string>();
  for (const g of groups) {
    const path = g.folder.trim();
    if (path && !have.has(path) && !found.has(path)) found.set(path, g.name);
  }
  return [...found].slice(0, limit).map(([path, by]) => ({
    path,
    name: path.split("/").filter(Boolean).at(-1) ?? path,
    by,
  }));
}

/** Pinned first, then by last use or by name. */
export const sortProjects = (
  all: readonly Project[],
  by: "recent" | "name",
  locale: string,
) =>
  [...all].sort(
    (a, b) =>
      Number(b.pinned) - Number(a.pinned) ||
      (by === "name" ? a.name.localeCompare(b.name, locale) : b.used - a.used),
  );
