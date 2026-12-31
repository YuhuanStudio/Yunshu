import { useState } from "react";
import { CommandPalette, Kbd, type CommandPaletteItem } from "@yuhuanowo/yunui";
import { t } from "../i18n/index.ts";

/** Jump to what is open, or open something: files from the computer, a page, the changes, the output. */
export default function QuickOpen({
  items,
  onAddress,
  onClose,
}: {
  items: readonly (CommandPaletteItem & { words: string })[];
  /** What was typed is a web address. */
  onAddress: (url: string) => CommandPaletteItem;
  onClose: () => void;
}) {
  const [query, setQuery] = useState("");
  const q = query.trim().toLowerCase();
  const shown: CommandPaletteItem[] = items
    .filter((x) => x.words.toLowerCase().includes(q))
    .map(({ words: _, ...x }) => ({
      ...x,
      onSelect: () => {
        onClose();
        x.onSelect?.();
      },
    }));
  if (/^(https?:\/\/|localhost|[\w-]+(\.[\w-]+)+)/i.test(query.trim())) {
    const go = onAddress(query.trim());
    shown.push({
      ...go,
      onSelect: () => {
        onClose();
        go.onSelect?.();
      },
    });
  }
  return (
    <CommandPalette
      open
      onClose={onClose}
      query={query}
      onQueryChange={setQuery}
      items={shown}
      empty={t("bench.quick.none")}
      labels={{
        placeholder: t("bench.quick.placeholder"),
        title: t("bench.quick.title"),
        close: t("shell.keys.close"),
      }}
      footer={
        <span className="flex items-center gap-3.5">
          <span className="flex items-center gap-1.5">
            <Kbd>↑↓</Kbd>
            {t("bench.quick.move")}
          </span>
          <span className="flex items-center gap-1.5">
            <Kbd>↵</Kbd>
            {t("bench.quick.open")}
          </span>
          <span className="flex items-center gap-1.5">
            <Kbd>esc</Kbd>
            {t("shell.keys.close")}
          </span>
        </span>
      }
    />
  );
}
