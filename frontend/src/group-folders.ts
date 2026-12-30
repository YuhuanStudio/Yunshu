import type { PickerOption } from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";
import type { Project } from "./project-store.ts";

/** The folders a group can work in: none, those of the projects, and the one it already has. */
export function folderOptions(
  projects: readonly Project[],
  current: string,
): PickerOption[] {
  const options: PickerOption[] = [
    { value: "", label: t("work.groups.folderNone") },
  ];
  for (const p of projects) {
    const path = p.path.trim();
    if (path && !options.some((o) => o.value === path))
      options.push({ value: path, label: p.name, description: path });
  }
  if (current && !options.some((o) => o.value === current))
    options.push({ value: current, label: current });
  return options;
}
