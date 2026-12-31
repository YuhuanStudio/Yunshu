import { copyLabels } from "../copy-labels.ts";
import { useEffect, useState } from "react";
import { Button, FileDropzone, CopyButton, Field } from "@yuhuanowo/yunui";
import { MediaEmptyState, MediaInspector } from "@yuhuanowo/yunui/patterns";
import { Download, ScanText } from "lucide-react";
import type { Connection } from "../api";
import { number } from "../i18n/format";
import { t } from "../i18n/index.ts";
import { runOcr } from "../ocr-api";
import { saveBlob } from "../save-blob";
import type { Engine } from "../ui";
import {
  ResultSlot,
  StudioLayout,
  MediaHistory,
  StudioModelField,
  dropLabels,
  ensureLoaded,
  useChosenModel,
  useRun,
  useStudioHistory,
  useServing,
  HistoryActions,
} from "./studio-parts";
import ContinueMenu from "../chat/ContinueMenu";
import { useHandoff } from "../handoff.ts";

interface Shown {
  id: string | null;
  blob: Blob;
  text: string;
  seconds: number | null;
}

/** Image in, text out through `/v1/ocr`. The route answers with text only (no boxes), so the picture sits beside the text. */
export function ReadSection({
  connection,
  engine,
  visible = true,
}: {
  connection: Connection;
  engine: Engine;
  visible?: boolean;
}) {
  const models = useServing(connection, engine, "read");
  const [model, setModel] = useChosenModel(models, connection.baseUrl, "ocr");
  const [file, setFile] = useState<File | null>(null);
  const [shown, setShown] = useState<Shown | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  const run = useRun();
  const history = useStudioHistory("read");

  useHandoff("read", (h) => {
    setShown(null);
    setFile(h.file);
  });

  const blob = file ?? shown?.blob ?? null;
  useEffect(() => {
    if (!blob) return setUrl(null);
    const u = URL.createObjectURL(blob);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [blob]);

  const go = () =>
    run.start(async (signal) => {
      if (!file) return;
      await ensureLoaded(connection, models, model, signal);
      const { result, ms } = await runOcr(connection, file, model, signal);
      const entry = await history.add({
        title: result.text.slice(0, 80) || file.name,
        model,
        meta: { text: result.text, seconds: ms / 1000 },
        blob: file,
      });
      setShown({
        id: entry.id,
        blob: file,
        text: result.text,
        seconds: ms / 1000,
      });
      setFile(null);
    }, t("studio.read.failed"));

  const save = (extension: string, type: string) =>
    shown &&
    saveBlob(
      `yunshu-read.${extension}`,
      new Blob([shown.text], { type: `${type};charset=utf-8` }),
    );

  const action = (
    <Button
      className="w-full"
      disabled={!model || !file || run.busy}
      disabledReason={
        run.busy
          ? undefined
          : !model
            ? t("studio.noModel")
            : !file
              ? t("studio.why.file")
              : undefined
      }
      onClick={() => void go()}
      data-testid="read-go"
    >
      {t("studio.read.run")}
    </Button>
  );
  const controls = (
    <>
      <StudioModelField
        models={models}
        value={model}
        onChange={setModel}
        label={t("studio.model")}
      />
      <Field label={t("studio.read.image")} hint={t("studio.read.hint")}>
        <FileDropzone
          accept="image/png,image/jpeg,image/webp,image/tiff,image/bmp"
          maxSize={10 * 1024 * 1024}
          paste={visible}
          labels={dropLabels()}
          items={
            file
              ? [
                  {
                    id: "file",
                    name: file.name,
                    size: file.size,
                    file,
                    status: "done",
                  },
                ]
              : []
          }
          onRemove={() => setFile(null)}
          onFiles={(f) => {
            setFile(f[0] ?? null);
            setShown(null);
          }}
          label={t("studio.read.drop")}
          hint={t("studio.read.dropHint")}
        />
      </Field>
    </>
  );

  return (
    <StudioLayout
      controls={controls}
      action={action}
      empty={!run.busy && !shown && !run.error && !run.cancelled}
      history={
        <MediaHistory
          entries={history.entries}
          onOpen={(e) => {
            if (!e.blob) return;
            setFile(null);
            setShown({
              id: e.id,
              blob: e.blob,
              text: String(e.meta.text ?? ""),
              seconds:
                typeof e.meta.seconds === "number" ? e.meta.seconds : null,
            });
          }}
          onRemove={(id) => void history.remove(id)}
          onDownload={(e) =>
            saveBlob(
              `yunshu-${e.id}.txt`,
              new Blob([String(e.meta.text ?? "")], {
                type: "text/plain;charset=utf-8",
              }),
            )
          }
        />
      }
      historyActions={
        <HistoryActions
          count={history.entries.length}
          onClear={() => void history.clear()}
        />
      }
    >
      <ResultSlot
        testId="read-result"
        minH="min-h-96"
        busy={run.busy}
        filled={!!url}
        onCancel={run.cancel}
        onRetry={() => void go()}
        error={run.error}
        cancelled={run.cancelled}
        status={
          models.find((m) => m.id === model)?.loaded === false
            ? t("studio.loadingModel")
            : t("studio.read.working")
        }
      >
        {url ? (
          <MediaInspector
            src={url}
            alt={t("studio.read.image")}
            labels={{
              preview: t("studio.read.image"),
              result: t("studio.read.result"),
              noBoxes: t("studio.read.noBoxes"),
            }}
            caption={
              blob
                ? [
                    blob instanceof File ? blob.name : "",
                    `${number(blob.size / 1024, 0)} KB`,
                    shown?.seconds != null
                      ? t("studio.read.took", { s: number(shown.seconds, 1) })
                      : "",
                  ]
                    .filter(Boolean)
                    .join(" · ")
                : undefined
            }
            result={
              shown ? (
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() => save("txt", "text/plain")}
                    >
                      <Download className="size-4" />
                      TXT
                    </Button>
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() => save("md", "text/markdown")}
                    >
                      <Download className="size-4" />
                      MD
                    </Button>
                    <CopyButton
                      value={shown.text}
                      labels={copyLabels(t("studio.copy"))}
                    />
                    {shown.text && (
                      <ContinueMenu
                        connection={connection}
                        engine={engine}
                        here="read"
                        subject={{ kind: "text", text: shown.text }}
                      />
                    )}
                  </div>
                  {shown.text ? (
                    <div
                      className="whitespace-pre-wrap"
                      data-testid="read-text"
                    >
                      {shown.text}
                    </div>
                  ) : (
                    <p className="m-0 text-muted-foreground">
                      {t("studio.read.nothing")}
                    </p>
                  )}
                </div>
              ) : (
                <p className="m-0 text-muted-foreground">
                  {run.busy ? t("studio.read.working") : t("studio.read.ready")}
                </p>
              )
            }
          />
        ) : (
          !run.busy && (
            <MediaEmptyState
              icon={ScanText}
              title={t("studio.read.emptyTitle")}
              description={t("studio.read.empty")}
            />
          )
        )}
      </ResultSlot>
    </StudioLayout>
  );
}
