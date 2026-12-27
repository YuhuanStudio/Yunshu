import { useState } from "react";
import { Button, confirm } from "@yuhuanowo/yunui";
import { requestJson, type Connection } from "./api.ts";
import { t } from "./i18n/index.ts";

/**
 * Ends a maintenance pause (`POST /v1/yunshu/maintenance {"paused": false}`). It asks first: a pause is
 * usually somebody's measurement or upgrade, and resuming reloads the models under it.
 */
export function ResumeServing({ connection }: { connection: Connection }) {
  const [error, setError] = useState<string | null>(null);
  async function resume() {
    setError(null);
    const sure = await confirm({
      variant: "warning",
      title: t("overview.resume.title"),
      message: t("overview.resume.description"),
      confirmText: t("overview.resume.action"),
      cancelText: t("overview.resume.keep"),
    });
    if (!sure) return;
    try {
      await requestJson(connection, "/yunshu/maintenance", {
        method: "POST",
        body: { paused: false },
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : t("overview.resume.failed"));
    }
  }
  return (
    <>
      <Button
        className="shrink-0"
        size="sm"
        variant="outline"
        onClick={() => void resume()}
      >
        {t("overview.resume.action")}
      </Button>
      {error && (
        <span role="alert" className="text-xs text-error">
          {error}
        </span>
      )}
    </>
  );
}
