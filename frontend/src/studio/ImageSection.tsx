import { useEffect, useRef, useState } from "react";
import {
  Button,
  FileDropzone,
  Input,
  Progress,
  SegmentedTray,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  Switch,
  Textarea,
} from "@yuhuanowo/yunui";
import { Copy, Download, ImagePlus, Shuffle, X } from "lucide-react";
import type { Connection } from "../api";
import { t } from "../i18n/index.ts";
import { saveBlob } from "../save-blob";
import type { Engine } from "../ui";
import {
  Field,
  KINDS,
  MediaHistory,
  ResultSlot,
  StudioLayout,
  StudioModelField,
  b64Blob,
  blobToB64,
  ensureLoaded,
  useBlobUrls,
  useChosenModel,
  useRun,
  useStudioHistory,
  useStudioModels,
} from "./studio-parts";
import { CanWaitSwitch, useCanWait } from "./can-wait";
import { IMAGE_SIZES, imageStreamStep, pngHasAlpha } from "./studio-lib";
import { postJson, postStream } from "./studio-net";

/**
 * The route takes up to this many reference images in all (Qwen-Image-2.1 edits; images.py ImageEditsRequest.images).
 * The engine does not report it per model yet, so this is the one number kept here (see READY-S43).
 */
const MAX_REFS = 10;

interface Shown {
  id: string;
  blob: Blob;
  url: string;
  alpha: boolean;
}
interface Ref {
  id: string;
  file: File | Blob;
  url: string;
}

const CHECKER =
  "bg-[length:16px_16px] bg-[linear-gradient(45deg,var(--border)_25%,transparent_25%,transparent_75%,var(--border)_75%),linear-gradient(45deg,var(--border)_25%,transparent_25%,transparent_75%,var(--border)_75%)] bg-[position:0_0,8px_8px]";

export function ImageSection({ connection, engine }: { connection: Connection; engine: Engine }) {
  const models = useStudioModels(engine, KINDS.image);
  const [model, setModel] = useChosenModel(models);
  const [mode, setMode] = useState<"generate" | "edit">("generate");
  const [prompt, setPrompt] = useState("");
  const [size, setSize] = useState("1024x1024");
  const [steps, setSteps] = useState("");
  const [seed, setSeed] = useState("");
  const [count, setCount] = useState(1);
  const [transparent, setTransparent] = useState(false);
  const [refs, setRefs] = useState<Ref[]>([]);
  const [shown, setShown] = useState<Shown[]>([]);
  const [preview, setPreview] = useState<string | null>(null);
  const [progress, setProgress] = useState<{ step: number; total: number } | null>(null);
  const run = useRun();
  const wait = useCanWait(connection, run.busy);
  const history = useStudioHistory("image");
  const urls = useBlobUrls(history.entries);
  const refsRef = useRef(refs);
  refsRef.current = refs;
  const shownRef = useRef(shown);
  shownRef.current = shown;

  useEffect(
    () => () => {
      refsRef.current.forEach((r) => URL.revokeObjectURL(r.url));
      shownRef.current.forEach((s) => URL.revokeObjectURL(s.url));
    },
    [],
  );

  const addRefs = (files: (File | Blob)[]) => {
    const images = files.filter((f) => f.type.startsWith("image/"));
    setRefs((prev) =>
      [
        ...prev,
        ...images.map((file) => ({
          id: `${Date.now()}${Math.random()}`,
          file,
          url: URL.createObjectURL(file),
        })),
      ].slice(0, MAX_REFS),
    );
    if (images.length) setMode("edit");
  };
  useEffect(() => {
    if (mode !== "edit") return;
    const onPaste = (e: ClipboardEvent) => {
      // hidden behind another tab: the paste is not for this section
      if (!/^#\/studio(\/image)?($|\?)/.test(location.hash)) return;
      const files = [...(e.clipboardData?.files ?? [])];
      if (files.some((f) => f.type.startsWith("image/"))) {
        e.preventDefault();
        addRefs(files);
      }
    };
    document.addEventListener("paste", onPaste);
    return () => document.removeEventListener("paste", onPaste);
  }, [mode]);

  const keep = async (blobs: Blob[], extra: Record<string, unknown>) => {
    const next: Shown[] = [];
    for (const blob of blobs) {
      const head = (await blobToB64(blob.slice(0, 48))) ;
      next.push({ id: `${Date.now()}${Math.random()}`, blob, url: URL.createObjectURL(blob), alpha: pngHasAlpha(head) });
      await history.add({ title: prompt, model, meta: { size, mode, ...extra }, blob });
    }
    shownRef.current.forEach((s) => URL.revokeObjectURL(s.url));
    setShown(next);
  };

  const canGo = !!model && (mode === "generate" ? prompt.trim() !== "" : prompt.trim() !== "" && refs.length > 0);
  const num = (s: string) => (s.trim() === "" ? undefined : Number(s));

  const go = (override?: { variationOf: Shown }) =>
    run.start(async (signal) => {
      setPreview(null);
      setProgress(null);
      await ensureLoaded(connection, models, model, signal);
      const common = {
        model,
        size,
        n: count,
        response_format: "b64_json",
        background: transparent ? "transparent" : "auto",
        ...(num(steps) ? { num_inference_steps: num(steps) } : {}),
        ...(num(seed) !== undefined ? { seed: num(seed) } : {}),
      };
      if (override) {
        const image = await blobToB64(override.variationOf.blob);
        const r = await postJson<{ data: { b64_json: string }[] }>(
          connection,
          "/images/variations",
          { json: { image, model, size, n: count, response_format: "b64_json" }, headers: wait.headers() },
          signal,
        );
        await keep(r.data.map((d) => b64Blob(d.b64_json, "image/png")), { variation: true });
        return;
      }
      if (mode === "edit") {
        const form = new FormData();
        refs.forEach((r) => form.append("image", r.file, "reference.png"));
        form.append("prompt", prompt);
        for (const [k, v] of Object.entries(common)) form.append(k, String(v));
        const r = await postJson<{ data: { b64_json: string }[] }>(connection, "/images/edits", { form, headers: wait.headers() }, signal);
        await keep(r.data.map((d) => b64Blob(d.b64_json, "image/png")), { refs: refs.length });
        return;
      }
      if (count === 1 && !transparent) {
        let final: string | null = null;
        let err = "";
        await postStream(
          connection,
          "/images/generations/stream",
          { ...common, prompt, preview_interval: 1 },
          (e) => {
            if (e.done) return;
            const s = imageStreamStep(e.data);
            if (s.kind === "progress") {
              setProgress({ step: s.step, total: s.total });
              if (s.preview) setPreview(`data:image/png;base64,${s.preview}`);
            } else if (s.kind === "final") final = s.image;
            else if (s.kind === "error") err = s.message;
          },
          signal,
          wait.headers(),
        );
        if (err) throw new Error(err);
        if (final) await keep([b64Blob(final, "image/png")], {});
        return;
      }
      const r = await postJson<{ data: { b64_json: string }[] }>(
        connection,
        "/images/generations",
        { json: { ...common, prompt }, headers: wait.headers() },
        signal,
      );
      await keep(r.data.map((d) => b64Blob(d.b64_json, "image/png")), {});
    }, t("studio.image.failed"));

  const percent = progress && progress.total ? (progress.step / progress.total) * 100 : undefined;

  const controls = (
    <>
      <SegmentedTray
        aria-label={t("studio.image.mode")}
        value={mode}
        onChange={setMode}
        options={[
          { value: "generate", label: t("studio.image.generate") },
          { value: "edit", label: t("studio.image.edit") },
        ]}
      />
      <StudioModelField models={models} value={model} onChange={setModel} label={t("studio.model")} />
      <Field label={t("studio.image.prompt")}>
        <Textarea
          value={prompt}
          rows={4}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder={mode === "edit" ? t("studio.image.editPlaceholder") : t("studio.image.placeholder")}
          data-testid="image-prompt"
        />
      </Field>
      {mode === "edit" && (
        <Field label={t("studio.image.refs", { n: refs.length, max: MAX_REFS })} hint={t("studio.image.refsHint")}>
          <div className="flex flex-wrap gap-2" data-testid="image-refs">
            {refs.map((r) => (
              <div key={r.id} className="relative size-16 overflow-hidden rounded-md border border-border">
                <img src={r.url} alt="" className="size-full object-cover" />
                <Button
                  size="icon"
                  variant="ghost"
                  aria-label={t("studio.remove")}
                  className="absolute right-0 top-0 size-5 min-h-0 rounded-bl bg-background/80 p-0"
                  onClick={() => {
                    URL.revokeObjectURL(r.url);
                    setRefs(refs.filter((x) => x.id !== r.id));
                  }}
                >
                  <X className="size-3" />
                </Button>
              </div>
            ))}
          </div>
          {refs.length < MAX_REFS && (
            <FileDropzone
              accept="image/*"
              multiple
              onFiles={addRefs}
              icon={<ImagePlus className="size-5" />}
              label={t("studio.image.drop")}
              hint={t("studio.image.dropHint")}
              className="mt-2"
            />
          )}
        </Field>
      )}
      <Field label={t("studio.image.size")}>
        <Select value={size} onValueChange={setSize}>
          <SelectTrigger aria-label={t("studio.image.size")}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {IMAGE_SIZES.map((s) => (
              <SelectItem key={s} value={s}>
                {s.replace("x", " × ")}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </Field>
      <div className="grid grid-cols-2 gap-3">
        <Field label={t("studio.steps")}>
          <Input
            inputMode="numeric"
            value={steps}
            onChange={(e) => setSteps(e.target.value.replace(/\D/g, ""))}
            placeholder={t("studio.engineDefault")}
          />
        </Field>
        <Field label={t("studio.seed")}>
          <div className="flex gap-1">
            <Input
              inputMode="numeric"
              value={seed}
              onChange={(e) => setSeed(e.target.value.replace(/\D/g, ""))}
              placeholder={t("studio.random")}
            />
            <Button size="icon" variant="outline" aria-label={t("studio.random")} onClick={() => setSeed(String(Math.floor(Math.random() * 2 ** 31)))}>
              <Shuffle className="size-4" />
            </Button>
          </div>
        </Field>
      </div>
      <Field label={t("studio.image.count")}>
        <SegmentedTray
          aria-label={t("studio.image.count")}
          value={String(count)}
          onChange={(v) => setCount(Number(v))}
          options={[1, 2, 3, 4].map((n) => ({ value: String(n), label: String(n) }))}
        />
      </Field>
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-sm font-medium">{t("studio.image.transparent")}</p>
          <p className="text-xs text-muted-foreground">{t("studio.image.transparentHint")}</p>
        </div>
        <Switch checked={transparent} onCheckedChange={setTransparent} label={t("studio.image.transparent")} />
      </div>
      <CanWaitSwitch wait={wait} />
      <Button className="w-full" disabled={!canGo || run.busy} onClick={() => void go()} data-testid="image-go">
        {mode === "edit" ? t("studio.image.runEdit") : t("studio.image.run")}
      </Button>
    </>
  );

  return (
    <StudioLayout controls={controls}>
      <ResultSlot
        testId="image-result"
        minH="min-h-[28rem]"
        busy={run.busy}
        held={wait.paused}
        filled={shown.length > 0}
        onCancel={run.cancel}
        error={run.error}
        cancelled={run.cancelled}
        status={
          wait.paused
            ? t("studio.canWaitPaused")
            : progress && progress.total
            ? t("studio.image.step", { step: progress.step, total: progress.total })
            : t("studio.working")
        }
      >
        {run.busy && <Progress className="mb-3" value={percent ?? (wait.paused ? 0 : undefined)} indeterminate={percent === undefined && !wait.paused} label={t("studio.progress")} />}
        {run.busy && preview ? (
          <img src={preview} alt={t("studio.image.previewAlt")} className="mx-auto max-h-[26rem] rounded-md object-contain opacity-80" />
        ) : shown.length ? (
          <div className={`grid gap-3 ${shown.length > 1 ? "sm:grid-cols-2" : ""}`} data-testid="image-shown">
            {shown.map((s) => (
              <figure key={s.id} className="space-y-2">
                <img
                  src={s.url}
                  alt={prompt}
                  className={`mx-auto max-h-[26rem] w-full rounded-md border border-border object-contain ${s.alpha ? CHECKER : ""}`}
                />
                <figcaption className="flex flex-wrap gap-2">
                  <Button size="sm" variant="outline" onClick={() => addRefs([s.blob])}>
                    <Copy className="size-4" />
                    {t("studio.image.useRef")}
                  </Button>
                  <Button size="sm" variant="outline" disabled={run.busy} onClick={() => void go({ variationOf: s })}>
                    <Shuffle className="size-4" />
                    {t("studio.image.variation")}
                  </Button>
                  <Button size="sm" variant="outline" onClick={() => saveBlob(`yunshu-${Date.now()}.png`, s.blob)}>
                    <Download className="size-4" />
                    {t("studio.download")}
                  </Button>
                </figcaption>
              </figure>
            ))}
          </div>
        ) : (
          !run.busy && <p className="m-auto text-sm text-muted-foreground">{t("studio.image.empty")}</p>
        )}
      </ResultSlot>
      <MediaHistory
        kind="image"
        entries={history.entries}
        urls={urls}
        onRemove={(id) => void history.remove(id)}
        onClear={() => void history.clear()}
        onDownload={(e) => e.blob && saveBlob(`yunshu-${e.id}.png`, e.blob)}
        onPreview={(e) => {
          if (!e.blob) return;
          shownRef.current.forEach((s) => URL.revokeObjectURL(s.url));
          setPrompt(e.title);
          setShown([{ id: e.id, blob: e.blob, url: URL.createObjectURL(e.blob), alpha: false }]);
        }}
        meta={(e) => <span>{String(e.meta.size ?? "")}</span>}
      />
    </StudioLayout>
  );
}
