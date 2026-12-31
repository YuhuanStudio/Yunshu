import {
  DropdownMenuItem,
  DropdownMenuSeparator,
  toast,
} from "@yuhuanowo/yunui";
import { Copy, Pencil, Pin, PinOff, SquarePen, Trash2 } from "lucide-react";
import { t } from "./i18n/index.ts";
import { newProjectChat, removeProject } from "./project-actions.ts";
import { updateProject, type Project } from "./project-store.ts";
import { copyText } from "./secure-context.ts";

/** The rows of a project's menu: the card, the project's page and the sidebar share them. */
export default function ProjectMenu({
  project,
  onEdit,
  onGo,
}: {
  project: Project;
  onEdit: () => void;
  /** Already on the project's page: no "open" row. */
  onPage?: boolean;
  /** After a row that goes elsewhere (the phone drawer shuts). */
  onGo?: () => void;
}) {
  return (
    <>
      <DropdownMenuItem
        onSelect={() => {
          newProjectChat(project.id);
          onGo?.();
        }}
      >
        <SquarePen size={14} />
        {t("projects.newChat")}
      </DropdownMenuItem>
      <DropdownMenuItem
        onSelect={() => updateProject(project.id, { pinned: !project.pinned })}
      >
        {project.pinned ? <PinOff size={14} /> : <Pin size={14} />}
        {project.pinned ? t("projects.unpin") : t("projects.pin")}
      </DropdownMenuItem>
      <DropdownMenuItem onSelect={onEdit}>
        <Pencil size={14} />
        {t("projects.edit")}
      </DropdownMenuItem>
      {project.path && (
        <>
          <DropdownMenuSeparator />
          <DropdownMenuItem
            onSelect={() =>
              void copyText(project.path).then(
                () => toast.success(t("projects.copied")),
                () => toast.error(t("projects.copyFailed")),
              )
            }
          >
            <Copy size={14} />
            {t("projects.copyPath")}
          </DropdownMenuItem>
        </>
      )}
      <DropdownMenuSeparator />
      <DropdownMenuItem
        className="text-error"
        onSelect={() => void removeProject(project)}
      >
        <Trash2 size={14} />
        {t("projects.remove")}
      </DropdownMenuItem>
    </>
  );
}
