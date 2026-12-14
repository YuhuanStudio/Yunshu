import { useEffect, useState } from "react";
import { Button, FileDropzone } from "@yuhuanowo/yunui";
import { Copy, Download } from "lucide-react";
import type { Connection } from "../api";
import { number } from "../i18n/format";
import { t } from "../i18n/index.ts";
import { runOcr } from "../ocr-api";
import { saveBlob } from "../save-blob";
import type { Engine } from "../ui";
import {
  Field,
  KINDS,
  ResultSlot,
  StudioLayout,
  StudioModelField,
  TextHistory,
  ensureLoaded,
  useChosenModel,
  useRun,
  useStudioHistory,
  useStudioModels,
} from "./studio-parts";
import { copyText } from "../secure-context.ts";

interface Shown {
  id: string | null;
  blob: Blob;
  text: string;
  seconds: number | null;
}

/** Image in, text out through `/v1/ocr`. The route answers with text only (no boxes), so the picture sits beside the text. */
export function ReadSection({ connection, engine }: { connection: Connection; engine: Engine }) {
  const models = useStudioModels(engine, KINDS.read);
  const [model, setModel] = useChosenModel(models);
  const [file, setFile] = useState<File | null>(null);
  const [shown, setShown] = useState<Shown | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  const run = useRun();
  const history = useStudioHistory("read");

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
      const entry = await history.add({ title: result.text.slice(0, 80) || file.name, model, meta: { text: result.text, seconds: ms / 1000 }, blob: file });
      setShown({ id: entry.id, blob: file, text: result.text, seconds: ms / 1000 });
      setFile(null);
    }, t("studio.read.failed"));

  const controls = (
    <>
      <StudioModelField models={models} value={model} onChange={setModel} label={t("studio.model")} />
      <Field label={t("studio.read.image")} hint={t("studio.read.hint")}>
        <FileDropzone
          accept="image/png,image/jpeg,image/webp,image/tiff,image/bmp"
          onFiles={(f) => {
            setFile(f[0] ?? null);
            setShown(null);
          }}
          label={file ? file.name : t("studio.read.drop")}
          hint={t("studio.read.dropHint")}
        />
      </Field>
      <Button className="w-full" disabled={!model || !file || run.busy} onClick={() => void go()} data-testid="read-go">
        {t("studio.read.run")}
      </Button>
    </>
  );

  return (
    <StudioLayout controls={controls}>
      <ResultSlot testId="read-result" minH="min-h-96" busy={run.busy} filled={!!url} onCancel={run.cancel} error={run.error} cancelled={run.cancelled} status={t("studio.read.working")}>
        {url ? (
          <div className="grid gap-3 md:grid-cols-2">
            <img src={url} alt={t("studio.read.image")} className="max-h-[28rem] w-full rounded-md border border-border object-contain" />
            <div className="space-y-2">
              {shown ? (
                <>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                    {shown.seconds != null && <span>{t("studio.read.took", { s: number(shown.seconds, 1) })}</span>}
                    <Button size="sm" variant="outline" onClick={() => void copyText(shown.text)}>
                      <Copy className="size-4" />
                      {t("studio.copy")}
                    </Button>
                    <Button size="sm" variant="outline" onClick={() => saveBlob("yunshu-read.txt", new Blob([shown.text], { type: "text/plain;charset=utf-8" }))}>
                      <Download className="size-4" />
                      TXT
                    </Button>
                    <Button size="sm" variant="outline" onClick={() => saveBlob("yunshu-read.md", new Blob([shown.text], { type: "text/markdown;charset=utf-8" }))}>
                      MD
                    </Button>
                  </div>
                  {shown.text ? (
                    <pre className="m-0 max-h-[26rem] overflow-auto whitespace-pre-wrap font-sans text-sm" data-testid="read-text">
                      {shown.text}
                    </pre>
                  ) : (
                    <p className="text-sm text-muted-foreground">{t("studio.read.nothing")}</p>
                  )}
                </>
              ) : (
                <p className="text-sm text-muted-foreground">{run.busy ? t("studio.read.working") : t("studio.read.ready")}</p>
              )}
            </div>
          </div>
        ) : (
          !run.busy && <p className="m-auto text-sm text-muted-foreground">{t("studio.read.empty")}</p>
        )}
      </ResultSlot>
      <TextHistory
        entries={history.entries}
        activeId={shown?.id}
        onOpen={(e) => {
          if (!e.blob) return;
          setFile(null);
          setShown({ id: e.id, blob: e.blob, text: String(e.meta.text ?? ""), seconds: typeof e.meta.seconds === "number" ? e.meta.seconds : null });
        }}
        onRemove={(id) => void history.remove(id)}
        onClear={() => void history.clear()}
      />
    </StudioLayout>
  );
}
