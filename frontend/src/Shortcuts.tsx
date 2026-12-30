import { ShortcutSheet } from "@yuhuanowo/yunui/patterns";
import { t, tr, useLocale } from "./i18n/index.ts";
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
] as const;

/** The keyboard shortcuts sheet (`?`): what each key does, grouped. YunUI draws it; this only supplies the bindings. */
export function ShortcutsSheet({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  useLocale();
  return (
    <ShortcutSheet
      open={open}
      onOpenChange={(o) => !o && onClose()}
      title={t("shell.keys.title")}
      description={t("shell.keys.desc")}
      closeLabel={t("shell.keys.close")}
      groups={[
        {
          title: t("shell.keys.general"),
          items: GENERAL.map((k) => ({
            // i18n-keys: shell.keys.item.
            label: tr(`shell.keys.item.${k.id}`),
            keys: k.keys,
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
      ]}
    />
  );
}
