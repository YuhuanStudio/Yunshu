import { useEffect, useState, useSyncExternalStore } from "react";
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
import type { Refusal } from "./admin-key.ts";
import { refusalKind } from "./refusal-kind.ts";
import { t, useLocale } from "./i18n/index.ts";
import { copyText } from "./secure-context.ts";

/** For a server older than `key-help`. */
const FALLBACK = "yunshu keys create console --scope admin";

type Help = { command: string; engine: string; elsewhere: boolean };

/** The server's own command, and the engine this console talks to. Public: asked without a key. */
async function keyHelp(base: string, signal: AbortSignal): Promise<Help> {
  const root = base.replace(/\/+$/, "").replace(/\/v1$/i, "");
  const fallback = { command: FALLBACK, engine: root, elsewhere: false };
  try {
    const response = await fetch(`${root}/v1/yunshu/key-help`, { signal });
    if (!response.ok) return fallback;
    const body = (await response.json()) as Record<string, unknown>;
    return {
      command: typeof body.command === "string" ? body.command : FALLBACK,
      engine: typeof body.engine === "string" ? body.engine : root,
      elsewhere: body.same_machine === false,
    };
  } catch {
    return fallback;
  }
}

/** Null when there is nothing to say yet: a first refusal that another key may simply lift. */
function reason({ status, text, retry }: Refusal): string | null {
  const kind = refusalKind(status, text);
  if (!retry && (kind === "unknown" || kind === "other")) return null;
  if (kind === "other" && text) return text;
  // i18n-keys: parts.adminKey.why.
  return t(`parts.adminKey.why.${kind}`);
}

/** Asked when the server refuses: paste an admin key and the call is sent again. */
export default function AdminKeyDialog() {
  useLocale();
  const request = useSyncExternalStore(subscribeKeyRequest, pendingKeyRequest);
  const [key, setKey] = useState("");
  const [help, setHelp] = useState<Help | null>(null);
  const [copied, setCopied] = useState(false);
  const base = request?.base;
  useEffect(() => {
    if (base === undefined) return;
    const controller = new AbortController();
    setCopied(false);
    void keyHelp(base, controller.signal).then((found) => {
      if (!controller.signal.aborted) setHelp(found);
    });
    return () => controller.abort();
  }, [base]);
  const close = (value: string | null) => {
    setKey("");
    answerKeyRequest(value);
  };
  const command = help?.command ?? FALLBACK;
  const why = request?.refusal ? reason(request.refusal) : null;
  return (
    <Dialog open={!!request} onOpenChange={(open) => !open && close(null)}>
      <DialogContent closeLabel={t("parts.adminKey.cancel")}>
        <form
          className="min-w-0 space-y-3"
          data-testid="admin-key-dialog"
          onSubmit={(e) => {
            e.preventDefault();
            if (key.trim()) close(key);
          }}
        >
          <DialogTitle>{t("parts.adminKey.title")}</DialogTitle>
          <DialogDescription>{t("parts.adminKey.body")}</DialogDescription>
          <p className="text-sm text-muted-foreground">
            {t(
              help?.elsewhere
                ? "parts.adminKey.runThere"
                : "parts.adminKey.runHere",
            )}
          </p>
          <div className="flex items-start gap-2">
            <p
              className="min-w-0 flex-1 rounded-lg bg-muted px-3 py-2 font-mono text-xs break-all select-all"
              data-testid="admin-key-command"
            >
              {command}
            </p>
            <Button
              type="button"
              size="sm"
              variant="secondary"
              onClick={() =>
                void copyText(command).then(
                  () => setCopied(true),
                  () => setCopied(false),
                )
              }
            >
              {t(copied ? "common.copied" : "common.copy")}
            </Button>
          </div>
          <PasswordInput
            aria-label={t("parts.adminKey.field")}
            placeholder={t("parts.adminKey.field")}
            autoComplete="off"
            value={key}
            labels={{
              show: t("settings.connection.showToken"),
              hide: t("settings.connection.hideToken"),
            }}
            onChange={(e) => setKey(e.target.value)}
          />
          {why && (
            <p role="alert" className="text-xs text-error">
              {why}
            </p>
          )}
          {help && (
            <p
              className="text-xs break-all text-muted-foreground"
              data-testid="admin-key-engine"
            >
              {t("parts.adminKey.engine", { url: help.engine })}
            </p>
          )}
          <div className="flex justify-end gap-2">
            <Button
              type="button"
              variant="secondary"
              onClick={() => close(null)}
            >
              {t("parts.adminKey.cancel")}
            </Button>
            <Button type="submit" disabled={!key.trim()}>
              {t("parts.adminKey.submit")}
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}
