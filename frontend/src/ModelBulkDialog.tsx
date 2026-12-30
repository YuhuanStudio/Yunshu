import { useState, type FormEvent } from "react";
import {
  Alert,
  Button,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  Field,
  Input,
} from "@yuhuanowo/yunui";
import type { Connection, EngineStatus } from "./api";
import { DrainChoice } from "./DrainChoice";
import { t } from "./i18n/index.ts";
import { unloadImpact } from "./model-impact";
import { ModelSize } from "./ModelSize";
import { modelLabel, type Model } from "./ui";

/** Asks before several models are unloaded or deleted, as strictly as for one: what is running is said and can be
 * waited for, and a delete has to be typed. */
export function ModelBulkDialog({
  kind,
  models,
  connection,
  status,
  onClose,
  onGo,
}: {
  kind: "unload" | "delete";
  models: readonly Model[];
  connection: Connection;
  status: EngineStatus | null;
  onClose: () => void;
  onGo: () => void;
}) {
  const [typed, setTyped] = useState("");
  const n = models.length;
  const running = models.reduce((sum, m) => {
    const impact = unloadImpact(status, m.id);
    return sum + impact.rows.length + impact.unattributed;
  }, 0);
  const go = () => {
    onClose();
    onGo();
  };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (typed.trim() === String(n)) go();
  };
  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent
        className="max-w-lg"
        closeLabel={t("models.unload.close")}
        data-testid="model-bulk-dialog"
      >
        <DialogTitle>
          {t(
            kind === "unload"
              ? "models.bulk.unloadTitle"
              : "models.bulk.deleteTitle",
            { n },
          )}
        </DialogTitle>
        <DialogDescription>
          {t(kind === "unload" ? "models.bulk.unload" : "models.bulk.delete")}
        </DialogDescription>
        <ul className="m-0 mt-4 max-h-56 list-none space-y-1 overflow-y-auto p-0 text-sm">
          {models.map((m) => (
            <li key={m.id} className="flex justify-between gap-3">
              <span className="min-w-0 truncate">{modelLabel(m.id)}</span>
              <span className="shrink-0 tabular-nums text-muted-foreground">
                <ModelSize gb={m.size_gb} />
              </span>
            </li>
          ))}
        </ul>
        {kind === "unload" ? (
          <>
            {running > 0 && (
              <Alert variant="warning" className="mt-4">
                {t("models.bulk.running", { n: running })}
              </Alert>
            )}
            <div className="mt-4 flex flex-wrap items-center justify-end gap-2">
              <Button size="sm" variant="ghost" onClick={onClose}>
                {t("models.manage.cancel")}
              </Button>
              <DrainChoice
                connection={connection}
                ids={models.map((m) => m.id)}
                running={running}
                idleLabel={t("models.actions.unload")}
                waitLabel={t("models.drain.unloadAfter")}
                interruptLabel={t("models.unload.confirmInterrupt")}
                onReady={go}
              />
            </div>
          </>
        ) : (
          <form className="mt-4 space-y-4" onSubmit={submit}>
            <Field label={t("models.bulk.deleteConfirm", { n })}>
              <Input
                inputMode="numeric"
                autoComplete="off"
                value={typed}
                onChange={(e) => setTyped(e.target.value)}
              />
            </Field>
            <div className="flex justify-end gap-2">
              <Button type="button" size="sm" variant="ghost" onClick={onClose}>
                {t("models.manage.cancel")}
              </Button>
              <Button
                type="submit"
                size="sm"
                variant="destructive"
                disabled={typed.trim() !== String(n)}
              >
                {t("models.manage.deleteModel")}
              </Button>
            </div>
          </form>
        )}
      </DialogContent>
    </Dialog>
  );
}
