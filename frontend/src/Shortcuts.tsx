import { ShortcutSheet } from "@yuhuanowo/yunui/patterns";
import { t, useLocale } from "./i18n/index.ts";
import { shortcutGroups } from "./shortcut-list";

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
      groups={shortcutGroups()}
    />
  );
}
