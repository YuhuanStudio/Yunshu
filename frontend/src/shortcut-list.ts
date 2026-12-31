import { t, tr } from "./i18n/index.ts";
import { CHORDS } from "./route";

const GENERAL = [
  { keys: ["⌘", "K"], id: "palette" },
  { keys: ["⌥", "N"], id: "newChat" },
  { keys: ["⌘", ","], id: "settings" },
  { keys: ["?"], id: "help" },
  { keys: ["Esc"], id: "esc" },
  { keys: ["Esc"], id: "stop" },
  { keys: ["Enter"], id: "send" },
  { keys: ["Shift", "Enter"], id: "newline" },
  { keys: ["↑"], id: "editLast" },
  { keys: ["⌘", "Enter"], id: "saveEdit" },
  { keys: ["⌘", "O"], id: "openNote" },
] as const;

const mac = /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent);
/** Elsewhere Ctrl does what ⌘ does, except for the settings, which only ⌘ opens. */
const keysOf = ({ keys, id }: (typeof GENERAL)[number]) =>
  mac || id === "settings" ? keys : keys.map((k) => (k === "⌘" ? "Ctrl" : k));

/** Every shortcut of the console, grouped: the `?` sheet and the settings page show this one list. */
export const shortcutGroups = (): {
  title: string;
  items: { label: string; keys: readonly string[] }[];
}[] => [
  {
    title: t("shell.keys.general"),
    items: GENERAL.map((k) => ({
      // i18n-keys: shell.keys.item.
      label: tr(`shell.keys.item.${k.id}`),
      keys: keysOf(k),
    })),
  },
  {
    title: t("shell.keys.goto"),
    items: Object.entries(CHORDS).map(([key, page]) => ({
      // i18n-keys: shell.page.
      label: tr(`shell.page.${page}`),
      keys: ["g", key],
    })),
  },
];
