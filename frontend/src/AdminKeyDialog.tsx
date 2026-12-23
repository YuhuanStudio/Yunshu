import { useState, useSyncExternalStore } from "react";
import {
  Button,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  PasswordInput,
} from "@yuhuanowo/yunui";
import {
  answerKeyRequest,
  pendingKeyRequest,
  subscribeKeyRequest,
} from "./admin-key.ts";
import { t, useLocale } from "./i18n/index.ts";

const COMMAND = "yunshu keys create NAME --scope admin";

/** Asked when the server refuses a change: paste an admin key and the change is sent again. */
export default function AdminKeyDialog() {
  useLocale();
  const request = useSyncExternalStore(subscribeKeyRequest, pendingKeyRequest);
  const [key, setKey] = useState("");
  const close = (value: string | null) => {
    setKey("");
    answerKeyRequest(value);
  };
  return (
    <Dialog open={!!request} onOpenChange={(open) => !open && close(null)}>
      <DialogContent closeLabel={t("errors.adminKey.cancel")}>
        <form
          className="space-y-3"
          data-testid="admin-key-dialog"
          onSubmit={(e) => {
            e.preventDefault();
            if (key.trim()) close(key);
          }}
        >
          <DialogTitle>{t("errors.adminKey.title")}</DialogTitle>
          <DialogDescription>{t("errors.adminKey.body")}</DialogDescription>
          <p className="overflow-x-auto rounded-lg bg-muted px-3 py-2 font-mono text-xs whitespace-nowrap select-all">
            {COMMAND}
          </p>
          <PasswordInput
            aria-label={t("errors.adminKey.field")}
            placeholder={t("errors.adminKey.field")}
            autoComplete="off"
            value={key}
            labels={{
              show: t("settings.connection.showToken"),
              hide: t("settings.connection.hideToken"),
            }}
            onChange={(e) => setKey(e.target.value)}
          />
          {request?.failed && (
            <p role="alert" className="text-xs text-error">
              {t("errors.adminKey.refused")}
            </p>
          )}
          <div className="flex justify-end gap-2">
            <Button
              type="button"
              variant="secondary"
              onClick={() => close(null)}
            >
              {t("errors.adminKey.cancel")}
            </Button>
            <Button type="submit" disabled={!key.trim()}>
              {t("errors.adminKey.submit")}
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
