import { useState } from "react";
import {
  Button,
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  Field,
  Input,
} from "@yuhuanowo/yunui";
import { ApiError, type Connection } from "../api";
import { t } from "../i18n/index.ts";
import { createProject, type Project } from "./api.ts";

/** The console's refusals come in English: the two a person can cause are said in their language. */
function said(e: unknown): string {
  const detail = e instanceof ApiError ? JSON.stringify(e.detail ?? "") : "";
  if (detail.includes("exists already")) return t("agent.folder.exists");
  if (detail.includes("usable folder name")) return t("agent.folder.bad");
  return e instanceof Error ? e.message : String(e);
}

/** One name, and an empty folder of that name under the first allowed directory. */
export default function NewFolder({
  connection,
  onClose,
  onMade,
}: {
  connection: Connection;
  onClose: () => void;
  onMade: (project: Project) => void;
}) {
  const [name, setName] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        aria-describedby={undefined}
        closeLabel={t("settings.admin.dismiss")}
      >
        <form
          className="contents"
          onSubmit={(e) => {
            e.preventDefault();
            if (!name.trim() || busy) return;
            setBusy(true);
            createProject(connection, name.trim())
              .then(onMade)
              .catch((x) => {
                setError(said(x));
                setBusy(false);
              });
          }}
        >
          <DialogHeader>
            <DialogTitle>{t("agent.folder.new")}</DialogTitle>
          </DialogHeader>
          <Field label={t("agent.folder.name")} error={error || undefined}>
            <Input
              autoFocus
              maxLength={120}
              value={name}
              onChange={(e) => {
                setName(e.target.value);
                setError("");
              }}
            />
          </Field>
          <DialogFooter>
            <Button type="submit" disabled={!name.trim() || busy}>
              {t("agent.folder.create")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
