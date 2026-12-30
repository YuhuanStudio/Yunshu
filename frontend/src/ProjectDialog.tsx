import { useState, type FormEvent } from "react";
import {
  Button,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  Field,
  Input,
  Textarea,
} from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";
import {
  recentFolders,
  useProjects,
  type Project,
  type ProjectFields,
} from "./project-store.ts";

/** New project, or the one given. Mounted only while it is open, so each opening starts from what is stored. */
export default function ProjectDialog({
  project,
  path: given,
  onSave,
  onClose,
}: {
  project?: Project;
  /** A new project's folder, when it is already known. */
  path?: string;
  onSave: (fields: ProjectFields) => void;
  onClose: () => void;
}) {
  const [name, setName] = useState(project?.name ?? "");
  const [description, setDescription] = useState(project?.description ?? "");
  const [path, setPath] = useState(project?.path ?? given ?? "");
  const folders = recentFolders(useProjects(), path);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    onSave({
      name: name.trim(),
      description: description.trim(),
      path: path.trim(),
    });
  };
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent data-testid="project-form">
        <DialogHeader>
          <DialogTitle>
            {project ? t("projects.editTitle") : t("work.projects.new")}
          </DialogTitle>
          <DialogDescription>{t("projects.formHelp")}</DialogDescription>
        </DialogHeader>
        <form className="flex flex-col gap-4" onSubmit={submit}>
          <Field label={t("work.projects.fieldName")}>
            <Input
              autoFocus
              maxLength={80}
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder={t("work.projects.namePlaceholder")}
            />
          </Field>
          <Field
            label={t("work.projects.fieldAbout")}
            optional
            labels={{ optional: t("work.optional") }}
          >
            <Textarea
              rows={3}
              maxLength={500}
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder={t("projects.aboutPlaceholder")}
            />
          </Field>
          <Field
            label={t("work.projects.fieldFolder")}
            optional
            labels={{ optional: t("work.optional") }}
            hint={t("projects.pathHint")}
          >
            <Input
              className="font-mono"
              autoCapitalize="off"
              autoComplete="off"
              spellCheck={false}
              value={path}
              onChange={(e) => setPath(e.target.value)}
              placeholder={t("projects.pathPlaceholder")}
            />
          </Field>
          {folders.length > 0 && (
            <div
              role="group"
              aria-label={t("projects.recentFolders")}
              data-testid="project-recent-folders"
              className="-mt-2 flex flex-wrap items-center gap-1.5"
            >
              <span className="text-xs text-muted-foreground">
                {t("projects.recentFolders")}
              </span>
              {folders.map((folder) => (
                <Button
                  key={folder}
                  type="button"
                  variant="outline"
                  size="sm"
                  className="max-w-full font-mono font-normal"
                  title={folder}
                  onClick={() => setPath(folder)}
                >
                  <span className="truncate">{folder}</span>
                </Button>
              ))}
            </div>
          )}
          <DialogFooter>
            <Button type="button" variant="secondary" onClick={onClose}>
              {t("work.cancel")}
            </Button>
            <Button type="submit" disabled={!name.trim()}>
              {project ? t("projects.save") : t("work.projects.create")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
