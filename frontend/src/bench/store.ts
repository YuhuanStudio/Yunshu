import { toAddress } from "./address.ts";
import { localStore } from "../local-store.ts";

/** The workbench's tabs, kept so the panel opens as it was left. A picked file lives only in memory. */

export type BenchTab =
  | { id: string; kind: "changes" | "files" | "output" }
  | { id: string; kind: "browser"; history: string[]; at: number }
  | { id: string; kind: "file"; name: string };

export interface BenchState {
  tabs: BenchTab[];
  active: string;
}

const isState = (v: unknown): v is BenchState =>
  typeof v === "object" &&
  v !== null &&
  typeof (v as BenchState).active === "string" &&
  Array.isArray((v as BenchState).tabs) &&
  (v as BenchState).tabs.every(
    (t) =>
      !!t &&
      typeof t.id === "string" &&
      (t.kind === "changes" ||
        t.kind === "files" ||
        t.kind === "output" ||
        (t.kind === "browser" && Array.isArray(t.history)) ||
        (t.kind === "file" && typeof t.name === "string")),
  );

export const benchStore = localStore<BenchState>(
  "yunshu.bench",
  {
    tabs: [
      { id: "changes", kind: "changes" },
      { id: "files", kind: "files" },
      { id: "browser", kind: "browser", history: [], at: -1 },
      { id: "output", kind: "output" },
    ],
    active: "changes",
  },
  isState,
);

export interface PickedFile {
  file: File;
  /** An object URL for pictures and PDFs, released when the tab closes. */
  url?: string;
  show: "text" | "image" | "pdf" | "none";
  text?: string;
  /** Only the start of a large text file was read. */
  cut?: boolean;
}

/** Outlives the panel, so closing and opening it keeps the files; a reload forgets them. */
export const picked = new Map<string, PickedFile>();

export const TEXT_LIMIT = 512 * 1024;

export async function readPicked(file: File): Promise<PickedFile> {
  if (file.type.startsWith("image/"))
    return { file, show: "image", url: URL.createObjectURL(file) };
  if (file.type === "application/pdf" || /\.pdf$/i.test(file.name))
    return {
      file,
      show: "pdf",
      url: URL.createObjectURL(new Blob([file], { type: "application/pdf" })),
    };
  const text = await file.slice(0, TEXT_LIMIT).text();
  if (text.includes("\0")) return { file, show: "none" };
  return { file, show: "text", text, cut: file.size > TEXT_LIMIT };
}

const newId = () => Math.random().toString(36).slice(2, 10);

export function selectTab(id: string) {
  benchStore.set((s) => ({ ...s, active: id }));
}

export function closeTab(id: string) {
  const file = picked.get(id);
  if (file?.url) URL.revokeObjectURL(file.url);
  picked.delete(id);
  benchStore.set((s) => {
    const at = s.tabs.findIndex((t) => t.id === id);
    const tabs = s.tabs.filter((t) => t.id !== id);
    return {
      tabs,
      active:
        s.active === id
          ? (tabs[Math.min(at, tabs.length - 1)]?.id ?? "")
          : s.active,
    };
  });
}

/** Show the one tab of this kind, opening it when it was closed. */
export function openKind(kind: "changes" | "files" | "output") {
  benchStore.set((s) => {
    const there = s.tabs.find((t) => t.kind === kind);
    return there
      ? { ...s, active: there.id }
      : { tabs: [...s.tabs, { id: kind, kind }], active: kind };
  });
}

/** A new browser tab, at an address when one is given and is a web address. */
export function newBrowser(typed = "") {
  const id = newId();
  const url = toAddress(typed);
  benchStore.set((s) => ({
    tabs: [
      ...s.tabs,
      {
        id,
        kind: "browser",
        history: url ? [url] : [],
        at: url ? 0 : -1,
      },
    ],
    active: id,
  }));
}

/** Each picked file gets its own tab; the empty "files" tab makes way for the first. */
export async function openFiles(files: Iterable<File>) {
  for (const file of files) {
    const read = await readPicked(file);
    const id = newId();
    picked.set(id, read);
    benchStore.set((s) => {
      const tab: BenchTab = { id, kind: "file", name: file.name };
      const empty = s.tabs.findIndex((t) => t.kind === "files");
      const tabs = [...s.tabs];
      if (empty >= 0) tabs.splice(empty, 1, tab);
      else tabs.push(tab);
      return { tabs, active: id };
    });
  }
}

export function goTo(id: string, url: string) {
  benchStore.set((s) => ({
    ...s,
    tabs: s.tabs.map((t) => {
      if (t.id !== id || t.kind !== "browser") return t;
      const history = [...t.history.slice(0, t.at + 1), url].slice(-30);
      return { ...t, history, at: history.length - 1 };
    }),
  }));
}

export function step(id: string, by: -1 | 1) {
  benchStore.set((s) => ({
    ...s,
    tabs: s.tabs.map((t) =>
      t.id === id && t.kind === "browser"
        ? { ...t, at: Math.max(0, Math.min(t.history.length - 1, t.at + by)) }
        : t,
    ),
  }));
}
