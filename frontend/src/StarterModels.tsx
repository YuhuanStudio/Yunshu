import { RecordList, RecordRow } from "@yuhuanowo/yunui/patterns";
import { SectionCard } from "@yuhuanowo/yunui/patterns";
import { useEffect, useState, type ReactNode } from "react";
import { Alert, Button, Badge } from "@yuhuanowo/yunui";

import { Download } from "lucide-react";
import {
  getStarters,
  listLocalModels,
  startDownload,
  UNSUPPORTED,
  type Starter,
} from "./admin-models-api";
import type { Connection } from "./api";
import { bytesText } from "./byte-format";
import { t, tr, has } from "./i18n/index.ts";

/** A first model for a machine that has none: the engine's own recommended list, one click to download.
 *  Renders `fallback` while it does not know, and when there is a model on disk already. */
export default function StarterModels({
  connection,
  fallback = null,
}: {
  connection: Connection;
  fallback?: ReactNode;
}) {
  const [starters, setStarters] = useState<Starter[] | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    setStarters(null);
    void Promise.all([
      listLocalModels(connection, false, controller.signal),
      getStarters(connection, controller.signal),
    ]).then(
      ([local, list]) => {
        if (local === UNSUPPORTED) return;
        if (local.models.some((m) => m.kind !== "drafter" && m.complete))
          return;
        setStarters(
          [...list].sort(
            (a, b) => Number(b.recommended) - Number(a.recommended),
          ),
        );
      },
      () => {},
    );
    return () => controller.abort();
  }, [connection]);
  if (!starters?.length) return <>{fallback}</>;
  const download = (repo: string) => {
    setBusy(repo);
    setError("");
    startDownload(connection, { repo }).then(
      () => {
        location.hash = "#/downloads";
      },
      (e: unknown) => {
        setBusy("");
        setError(e instanceof Error ? e.message : String(e));
      },
    );
  };
  return (
    <SectionCard
      icon={<Download />}
      title={t("models.starters.title")}
      description={t("models.starters.description")}
      footer={
        error && (
          <div role="alert">
            <Alert variant="error">{error}</Alert>
          </div>
        )
      }
    >
      <RecordList className="-mx-3" data-testid="starter-models">
        {starters.map((s) => {
          const name = s.repo.slice(s.repo.indexOf("/") + 1);
          const role = `models.starters.role.${name.replaceAll(".", "_")}`;
          return (
            <RecordRow
              key={s.repo}
              title={name}
              badges={
                s.recommended && (
                  <Badge variant="secondary">
                    {t("models.starters.recommended")}
                  </Badge>
                )
              }
              description={[
                // i18n-keys: models.starters.role.
                has(role) ? tr(role) : null,
                bytesText(s.weightsGb * 1e9),
                t(`downloads.fit.${s.verdict}`),
              ]
                .filter(Boolean)
                .join(" · ")}
              actions={
                <Button
                  size="sm"
                  variant={s.recommended ? "default" : "secondary"}
                  disabled={!!busy || s.verdict === "wont_fit"}
                  aria-label={`${t("models.starters.download")} ${s.repo}`}
                  onClick={() => download(s.repo)}
                >
                  {busy === s.repo
                    ? t("downloads.add.checking")
                    : t("models.starters.download")}
                </Button>
              }
            />
          );
        })}
      </RecordList>
    </SectionCard>
  );
}
