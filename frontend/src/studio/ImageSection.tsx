import { Suspense, useEffect, useMemo, useRef, useState } from "react";
import {
  Button,
  Field,
  FileDropzone,
  NumberInput,
  Picker,
  Progress,
  SegmentedTray,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  Slider,
  Switch,
  Textarea,
  confirm,
} from "@yuhuanowo/yunui";
import {
  MediaEmptyState,
  MediaGallery,
  ImagePreview,
  MediaInspector,
} from "@yuhuanowo/yunui/patterns";
import {
  Download,
  Heart,
  Image as ImageIcon,
  ImagePlus,
  LayoutGrid,
  Maximize2,
  RotateCcw,
  Shuffle,
  Trash2,
} from "lucide-react";
import { getModel, type Connection } from "../api";
import { t, tr } from "../i18n/index.ts";
import { lazyPart } from "../lazy-page";
import { parseRoute } from "../route.ts";
import { saveBlob } from "../save-blob";
import type { Engine } from "../ui";
import {
  MediaHistory,
  ResultSlot,
  SeedField,
  StudioLayout,
  StudioModelField,
  b64Blob,
  blobToB64,
  dropLabels,
  ensureLoaded,
  galleryLabels,
  useBlobUrls,
  useChosenModel,
  useRun,
  useStudioHistory,
  useServing,
  MoreSettings,
  HistoryActions,
} from "./studio-parts";
import ContinueMenu from "../chat/ContinueMenu";
import { useHandoff } from "../handoff.ts";
import { CanWaitSwitch, useCanWait } from "./can-wait";
import { newId, type StudioEntry } from "./studio-history";
import {
  imageStreamStep,
  pngHasAlpha,
  sizesWithin,
  upscaleSize,
} from "./studio-lib";
import { useModelCards } from "../model-takes.ts";
import { postJson, postStream } from "./studio-net";

const Lightbox = lazyPart(() =>
  import("@yuhuanowo/yunui/content").then((m) => ({
    default: m.ImageLightbox,
  })),
);

/** Reference images in all, when the model's card does not say (Qwen-Image-2.1 edits take this many). */
const MAX_REFS = 10;

const STYLES = ["photo", "cinema", "watercolor", "anime", "render", "poster"];

interface Ref {
  id: string;
  file: File | Blob;
  url: string;
}
/** What the route takes for this model (the card's `request_parameters`); null when the card could not be read. */
type Takes = Record<string, { max?: number; default?: unknown }> | null;

function useTakes(connection: Connection, model: string): Takes {
  const [takes, setTakes] = useState<{ model: string; takes: Takes }>({
    model: "",
    takes: null,
  });
  useEffect(() => {
    if (!model) return;
    let live = true;
    getModel(connection, model)
      .then((card) => {
        const found = (card.yunshu as { request_parameters?: Takes })
          ?.request_parameters;
        if (live && found && Object.keys(found).length)
          setTakes({ model, takes: found });
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [connection, model]);
  return takes.model === model ? takes.takes : null;
}

const asRef = (file: File | Blob): Ref => ({
  id: newId("ref"),
  file,
  url: URL.createObjectURL(file),
});

/** One file of a dropzone's list. */
const listed = (r: Ref, name: string) => ({
  id: r.id,
  name: r.file instanceof File ? r.file.name : name,
  size: r.file.size,
  previewUrl: r.url,
  status: "done" as const,
});

export function ImageSection({
  connection,
  engine,
  visible = true,
}: {
  connection: Connection;
  engine: Engine;
  visible?: boolean;
}) {
  const [mode, setMode] = useState<"generate" | "edit" | "upscale">("generate");
  const drawers = useServing(connection, engine, "draw");
  const editors = useServing(connection, engine, "edit");
  const cards = useModelCards(connection, engine.status?.models);
  // a model that only makes pictures bigger has its own place
  const upscalers = useMemo(
    () => editors.filter((m) => cards.get(m.id)?.upscales),
    [editors, cards],
  );
  const painters = useMemo(
    () => drawers.filter((m) => !cards.get(m.id)?.upscales),
    [drawers, cards],
  );
  const models = mode === "upscale" ? upscalers : painters;
  // the default of "draw" never names an upscaler: that place keeps its own choice
  const [painter, setPainter] = useChosenModel(
    painters,
    connection.baseUrl,
    "draw",
  );
  const [bigger, setBigger] = useState("");
  const model =
    mode === "upscale"
      ? (upscalers.find((m) => m.id === bigger)?.id ?? upscalers[0]?.id ?? "")
      : painter;
  const setModel = mode === "upscale" ? setBigger : setPainter;
  const takes = useTakes(connection, model);
  const [factor, setFactor] = useState(2);
  const [softness, setSoftness] = useState<number | null>(null);
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [size, setSize] = useState("1024x1024");
  const [steps, setSteps] = useState("");
  const [guidance, setGuidance] = useState("");
  const [seed, setSeed] = useState("");
  const [count, setCount] = useState(1);
  const [transparent, setTransparent] = useState(false);
  const [metadata, setMetadata] = useState(false);
  const [strength, setStrength] = useState<number | null>(null);
  const [refs, setRefs] = useState<Ref[]>([]);
  const [mask, setMask] = useState<Ref | null>(null);
  const [control, setControl] = useState<Ref | null>(null);
  const [controlScale, setControlScale] = useState<number | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [progress, setProgress] = useState<{
    step: number;
    total: number;
  } | null>(null);
  /** The pictures in the result area: the last run's, or one picked from the history. */
  const [shown, setShown] = useState<string[]>([]);
  const [picked, setPicked] = useState("");
  const [viewing, setViewing] = useState(false);
  const last = useRef<StudioEntry | undefined>(undefined);
  const run = useRun();
  const wait = useCanWait(connection, run.busy);
  const history = useStudioHistory("image");
  const urls = useBlobUrls(history.entries);
  const held = useRef<Ref[]>([]);
  held.current = [
    ...refs,
    ...(mask ? [mask] : []),
    ...(control ? [control] : []),
  ];
  useEffect(
    () => () => held.current.forEach((r) => URL.revokeObjectURL(r.url)),
    [],
  );

  const editing = mode === "edit";
  const upscaling = mode === "upscale";
  const maxRefs = upscaling ? 1 : (takes?.input_references?.max ?? MAX_REFS);
  const sizes = sizesWithin(takes?.size?.max);
  // an upscaler has one step: nothing to choose
  const stepped = takes?.num_inference_steps?.max !== 1;
  // without a card every field stands, and the engine refuses by name what the model cannot use
  const guided = !takes || !!takes.guidance_scale;

  const addRefs = (files: (File | Blob)[]) => {
    const images = files.filter((f) => f.type.startsWith("image/"));
    if (!images.length) return;
    setRefs((prev) => [...prev, ...images.map(asRef)].slice(-maxRefs));
    setMode((m) => (m === "upscale" ? m : "edit"));
  };
  const removeRef = (id: string) => {
    const gone = refs.find((r) => r.id === id);
    if (gone) URL.revokeObjectURL(gone.url);
    setRefs(refs.filter((r) => r.id !== id));
  };
  const one = (set: typeof setMask, file: File | null) =>
    set((was) => {
      if (was) URL.revokeObjectURL(was.url);
      return file ? asRef(file) : null;
    });

  useEffect(() => {
    if (!visible) return;
    const onPaste = (e: ClipboardEvent) => {
      if (
        e.defaultPrevented ||
        !/^#\/studio(\/image)?($|\?)/.test(location.hash)
      )
        return;
      const files = [...(e.clipboardData?.files ?? [])];
      if (files.some((f) => f.type.startsWith("image/"))) {
        e.preventDefault();
        addRefs(files);
      }
    };
    document.addEventListener("paste", onPaste);
    return () => document.removeEventListener("paste", onPaste);
  }, [visible, maxRefs]);

  const num = (s: string) => (s.trim() === "" ? undefined : Number(s));
  const canGo =
    !!model &&
    (upscaling
      ? refs.length > 0
      : prompt.trim() !== "" && (!editing || refs.length > 0));

  const go = (variationOf?: StudioEntry) =>
    run.start(async (signal) => {
      last.current = variationOf;
      setPreview(null);
      setProgress(null);
      await ensureLoaded(connection, models, model, signal);
      const batch = newId("run");
      const settings = {
        model,
        size,
        ...(num(steps) ? { num_inference_steps: num(steps) } : {}),
        ...(num(seed) !== undefined ? { seed: num(seed) } : {}),
        ...(guided && negative.trim()
          ? { negative_prompt: negative.trim() }
          : {}),
        ...(guided && num(guidance) !== undefined
          ? { guidance_scale: num(guidance) }
          : {}),
      };
      const common = {
        ...settings,
        n: count,
        response_format: "b64_json",
        background: transparent ? "transparent" : "auto",
        ...(metadata ? { embed_metadata: true } : {}),
      };
      const keep = async (
        images: string[],
        title: string,
        extra: Record<string, unknown>,
      ) => {
        const ids: string[] = [];
        for (const b64 of images) {
          const entry = await history.add({
            title,
            model,
            meta: {
              size,
              mode,
              batch,
              alpha: pngHasAlpha(b64),
              ...(num(seed) !== undefined ? { seed: num(seed) } : {}),
              ...(num(steps) ? { steps: num(steps) } : {}),
              ...(guided && negative.trim()
                ? { negative: negative.trim() }
                : {}),
              ...(guided && num(guidance) !== undefined
                ? { guidance: num(guidance) }
                : {}),
              ...extra,
            },
            blob: b64Blob(b64, "image/png"),
          });
          ids.push(entry.id);
        }
        setShown(ids);
        setPicked(ids[0] ?? "");
      };
      type Made = { data: { b64_json: string }[] };
      const of = (r: Made) => r.data.map((d) => d.b64_json);
      if (variationOf) {
        const image = await blobToB64(variationOf.blob as Blob);
        const r = await postJson<Made>(
          connection,
          "/images/variations",
          {
            json: { image, model, size, n: count, response_format: "b64_json" },
            headers: wait.headers(),
          },
          signal,
        );
        await keep(of(r), variationOf.title, { variation: true });
        return;
      }
      if (upscaling) {
        const source = refs[0].file;
        const picture = await createImageBitmap(source);
        const target = upscaleSize(
          picture.width,
          picture.height,
          factor,
          takes?.size?.max,
        );
        picture.close();
        const r = await postJson<Made>(
          connection,
          "/images/edits",
          {
            json: {
              image: await blobToB64(source),
              model,
              size: target,
              response_format: "b64_json",
              ...(softness !== null ? { softness } : {}),
              ...(num(seed) !== undefined ? { seed: num(seed) } : {}),
            },
            headers: wait.headers(),
          },
          signal,
        );
        await keep(
          of(r),
          t("studio.image.upscaled", {
            size: target.replace("x", " × "),
          }),
          {
            size: target,
            upscale: factor,
          },
        );
        return;
      }
      if (editing) {
        const form = new FormData();
        refs.forEach((r) => form.append("image", r.file, "reference.png"));
        if (mask && takes?.mask) form.append("mask", mask.file, "mask.png");
        form.append("prompt", prompt);
        for (const [k, v] of Object.entries(common)) form.append(k, String(v));
        if (strength !== null && takes?.denoise_strength)
          form.append("denoise_strength", String(strength));
        const r = await postJson<Made>(
          connection,
          "/images/edits",
          { form, headers: wait.headers() },
          signal,
        );
        await keep(of(r), prompt, { refs: refs.length });
        return;
      }
      const guide =
        control && takes?.control_image
          ? {
              control_image: await blobToB64(control.file),
              ...(controlScale !== null ? { control_scale: controlScale } : {}),
            }
          : null;
      // the step previews come on the stream route, which takes one picture without a control image, and only a
      // model whose card says it has a halfway picture
      const previews = !takes || !!takes.partial_images;
      if (previews && count === 1 && !transparent && !guide) {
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
        if (final) await keep([final], prompt, {});
        return;
      }
      const r = await postJson<Made>(
        connection,
        "/images/generations",
        { json: { ...common, ...guide, prompt }, headers: wait.headers() },
        signal,
      );
      await keep(of(r), prompt, {});
    }, t("studio.image.failed"));

  const percent =
    progress && progress.total
      ? (progress.step / progress.total) * 100
      : undefined;
  const results = shown.flatMap(
    (id) => history.entries.find((e) => e.id === id) ?? [],
  );
  const current = results.find((e) => e.id === picked) ?? results[0];

  /** Put a picture's settings back into the panel. */
  const reuse = (e: StudioEntry) => {
    const m = e.meta;
    setPrompt(e.title);
    if (typeof m.size === "string") setSize(m.size);
    setSeed(typeof m.seed === "number" ? String(m.seed) : "");
    setSteps(typeof m.steps === "number" ? String(m.steps) : "");
    setGuidance(typeof m.guidance === "number" ? String(m.guidance) : "");
    setNegative(typeof m.negative === "string" ? m.negative : "");
  };
  // a picture handed over from elsewhere is the source of the next one
  useHandoff("image", (h) => addRefs([h.file]));
  // the chat hands over a picture (`?work=`): it and its settings open here, and the address forgets it
  useEffect(() => {
    const ask = () => {
      const { page, sub, query } = parseRoute(location.hash);
      const id = query.get("work");
      if (!id || page !== "studio" || (sub ?? "image") !== "image") return;
      const e = history.entries.find(
        (x) => x.id === id || x.meta.source === id,
      );
      if (!e) return;
      setShown([e.id]);
      setPicked(e.id);
      // an enlarged picture was made from a picture, not from a description
      if (e.meta.upscale === undefined) {
        setMode("generate");
        reuse(e);
      }
      window.history.replaceState(null, "", "#/studio/image");
    };
    ask();
    addEventListener("hashchange", ask);
    return () => removeEventListener("hashchange", ask);
  }, [history.entries]);
  const drop = async (id: string) => {
    const sure = await confirm({
      variant: "danger",
      title: t("studio.deleteTitle"),
      message: history.entries.find((e) => e.id === id)?.title,
      confirmText: t("studio.delete"),
      cancelText: t("studio.cancel"),
    });
    if (sure) await history.remove(id);
  };
  const download = (e: StudioEntry) =>
    e.blob && saveBlob(`yunshu-${e.id}.png`, e.blob);
  const info = (e: StudioEntry) => {
    const m = e.meta;
    return [
      String(m.size ?? "").replace("x", " × "),
      typeof m.seed === "number" ? t("studio.seedIs", { n: m.seed }) : "",
      typeof m.steps === "number" ? `${t("studio.steps")} ${m.steps}` : "",
      typeof m.guidance === "number"
        ? `${t("studio.image.guidance")} ${m.guidance}`
        : "",
      m.alpha ? t("studio.image.alpha") : "",
      typeof m.refs === "number"
        ? t("studio.image.fromRefs", { n: m.refs })
        : "",
      m.variation ? t("studio.image.isVariation") : "",
    ]
      .filter(Boolean)
      .join(" · ");
  };

  const action = (
    <Button
      className="w-full"
      disabled={!canGo || run.busy}
      disabledReason={
        run.busy
          ? undefined
          : !model
            ? t("studio.noModel")
            : !upscaling && !prompt.trim()
              ? t("studio.why.prompt")
              : (editing || upscaling) && !refs.length
                ? t("studio.why.file")
                : undefined
      }
      onClick={() => void go()}
      data-testid="image-go"
    >
      {upscaling
        ? t("studio.image.runUpscale")
        : editing
          ? t("studio.image.runEdit")
          : t("studio.image.run")}
    </Button>
  );
  const controls = (
    <>
      <SegmentedTray
        aria-label={t("studio.image.mode")}
        value={mode}
        onChange={setMode}
        options={[
          { value: "generate", label: t("studio.image.generate") },
          { value: "edit", label: t("studio.image.edit") },
          ...(upscalers.length
            ? [
                {
                  value: "upscale" as const,
                  label: t("studio.image.upscale"),
                },
              ]
            : []),
        ]}
      />
      <StudioModelField
        models={models}
        value={model}
        onChange={setModel}
        label={t("studio.model")}
      />
      {upscaling && (
        <>
          <Field label={t("studio.image.source")}>
            <div data-testid="image-refs">
              <FileDropzone
                accept="image/*"
                labels={dropLabels()}
                icon={<ImagePlus />}
                label={t("studio.image.drop")}
                items={refs.map((r, i) => listed(r, String(i + 1)))}
                onFiles={addRefs}
                onRemove={removeRef}
              />
            </div>
          </Field>
          <Field label={t("studio.image.factor")}>
            <SegmentedTray
              aria-label={t("studio.image.factor")}
              value={String(factor)}
              onChange={(v) => setFactor(Number(v))}
              options={[2, 3, 4].map((n) => ({
                value: String(n),
                label: `${n}×`,
              }))}
            />
          </Field>
          <Field
            label={t("studio.image.softness", {
              x: (softness ?? Number(takes?.softness?.default ?? 0)).toFixed(2),
            })}
            hint={t("studio.image.softnessHint")}
          >
            <Slider
              min={0}
              max={1}
              step={0.05}
              value={[softness ?? Number(takes?.softness?.default ?? 0)]}
              onValueChange={(v) => setSoftness(v[0] ?? null)}
              label={t("studio.image.softness", {
                x: (softness ?? 0).toFixed(2),
              })}
            />
          </Field>
        </>
      )}
      {!upscaling && (
        <>
          <Field label={t("studio.image.prompt")}>
            <Textarea
              autoGrow
              maxRows={16}
              rows={4}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && canGo) {
                  e.preventDefault();
                  void go();
                }
              }}
              placeholder={
                editing
                  ? t("studio.image.editPlaceholder")
                  : t("studio.image.placeholder")
              }
              data-testid="image-prompt"
            />
          </Field>
          <Field label={t("studio.style.label")}>
            <Picker
              className="w-full"
              aria-label={t("studio.style.label")}
              value=""
              searchable={false}
              options={STYLES.map((key) => ({
                value: key,
                // i18n-keys: studio.style.
                label: tr(`studio.style.${key}.name`),
                description: tr(`studio.style.${key}.words`),
              }))}
              labels={{ placeholder: t("studio.style.add") }}
              onChange={(key: string) => {
                // the words go into the prompt, where they can be read and changed
                const words = tr(`studio.style.${key}.words`);
                setPrompt((p) => (p.trim() ? `${p.trim()}, ${words}` : words));
              }}
            />
          </Field>
          {editing && (
            <>
              <Field
                label={t("studio.image.refs", { n: refs.length, max: maxRefs })}
                hint={t("studio.image.refsHint")}
              >
                <div data-testid="image-refs">
                  <FileDropzone
                    accept="image/*"
                    multiple
                    maxFiles={maxRefs}
                    labels={dropLabels()}
                    icon={<ImagePlus />}
                    label={t("studio.image.drop")}
                    hint={t("studio.image.dropHint")}
                    items={refs.map((r, i) => listed(r, String(i + 1)))}
                    onFiles={addRefs}
                    onRemove={removeRef}
                  />
                </div>
              </Field>
            </>
          )}
          <Field label={t("studio.image.size")}>
            <Select value={size} onValueChange={setSize}>
              <SelectTrigger aria-label={t("studio.image.size")}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {sizes.map((s) => (
                  <SelectItem key={s} value={s}>
                    {s.replace("x", " × ")}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <Field label={t("studio.image.count")}>
            <SegmentedTray
              aria-label={t("studio.image.count")}
              value={String(count)}
              onChange={(v) => setCount(Number(v))}
              options={[1, 2, 3, 4].map((n) => ({
                value: String(n),
                label: String(n),
              }))}
            />
          </Field>
        </>
      )}
      {!upscaling && (
        <MoreSettings>
          {takes?.lora && (
            <p className="m-0 text-xs text-muted-foreground">
              {t("studio.image.loraHint")}
            </p>
          )}
          {guided && (
            <Field
              label={t("studio.image.negative")}
              hint={takes ? undefined : t("studio.image.guidedOnly")}
            >
              <Textarea
                autoGrow
                maxRows={8}
                rows={2}
                value={negative}
                onChange={(e) => setNegative(e.target.value)}
              />
            </Field>
          )}
          {editing && (
            <>
              {takes?.mask && (
                <Field
                  label={t("studio.image.mask")}
                  hint={t("studio.image.maskHint")}
                >
                  <FileDropzone
                    accept="image/png,image/webp"
                    labels={dropLabels()}
                    label={t("studio.image.drop")}
                    items={mask ? [listed(mask, "mask")] : []}
                    onFiles={(f) => one(setMask, f[0] ?? null)}
                    onRemove={() => one(setMask, null)}
                  />
                </Field>
              )}
              {takes?.denoise_strength && (
                <Field
                  label={t("studio.image.strength", {
                    x:
                      strength === null
                        ? t("studio.engineDefault")
                        : strength.toFixed(2),
                  })}
                  hint={t("studio.image.strengthHint")}
                >
                  <Slider
                    min={0}
                    max={1}
                    step={0.05}
                    value={[
                      strength ?? Number(takes.denoise_strength.default ?? 0.6),
                    ]}
                    onValueChange={(v) => setStrength(v[0] ?? null)}
                    label={t("studio.image.strength", {
                      x: (strength ?? 0).toFixed(2),
                    })}
                  />
                </Field>
              )}
            </>
          )}
          <div className="grid grid-cols-2 gap-3">
            {stepped && (
              <Field label={t("studio.steps")}>
                <NumberInput
                  allowEmpty
                  steppers={false}
                  min={1}
                  max={100}
                  value={steps === "" ? undefined : Number(steps)}
                  onChange={(v) => setSteps(v === undefined ? "" : String(v))}
                  placeholder={String(
                    takes?.num_inference_steps?.default ??
                      t("studio.engineDefault"),
                  )}
                />
              </Field>
            )}
            {guided && (
              <Field label={t("studio.image.guidance")}>
                <NumberInput
                  allowEmpty
                  steppers={false}
                  min={0}
                  max={30}
                  step={0.5}
                  value={guidance === "" ? undefined : Number(guidance)}
                  onChange={(v) =>
                    setGuidance(v === undefined ? "" : String(v))
                  }
                  placeholder={t("studio.engineDefault")}
                />
              </Field>
            )}
          </div>
          <Field label={t("studio.seed")}>
            <SeedField value={seed} onChange={setSeed} />
          </Field>
          {!editing && takes?.control_image && (
            <Field
              label={t("studio.image.control")}
              hint={t("studio.image.controlHint")}
            >
              <FileDropzone
                accept="image/png,image/jpeg,image/webp"
                labels={dropLabels()}
                label={t("studio.image.drop")}
                items={control ? [listed(control, "control")] : []}
                onFiles={(f) => one(setControl, f[0] ?? null)}
                onRemove={() => one(setControl, null)}
              />
            </Field>
          )}
          {!editing && takes?.control_image && control && (
            <Field
              label={t("studio.image.controlScale", {
                x:
                  controlScale === null
                    ? t("studio.engineDefault")
                    : controlScale.toFixed(2),
              })}
            >
              <Slider
                min={0}
                max={2}
                step={0.05}
                value={[controlScale ?? 1]}
                onValueChange={(v) => setControlScale(v[0] ?? null)}
                label={t("studio.image.controlScale", {
                  x: (controlScale ?? 1).toFixed(2),
                })}
              />
            </Field>
          )}
          <Field
            layout="row"
            label={t("studio.image.transparent")}
            hint={t("studio.image.transparentHint")}
          >
            <Switch checked={transparent} onCheckedChange={setTransparent} />
          </Field>
          <Field
            layout="row"
            label={t("studio.image.metadata")}
            hint={t("studio.image.metadataHint")}
          >
            <Switch checked={metadata} onCheckedChange={setMetadata} />
          </Field>
          <CanWaitSwitch wait={wait} />
        </MoreSettings>
      )}
    </>
  );

  return (
    <>
      <StudioLayout
        controls={controls}
        action={action}
        empty={!run.busy && !current && !run.error && !run.cancelled}
        history={
          <MediaHistory
            grid
            entries={history.entries}
            onOpen={(e) => {
              setPrompt(e.title);
              setShown([e.id]);
              setPicked(e.id);
            }}
            onRemove={(id) => void drop(id)}
            onDownload={download}
            meta={(e) => String(e.meta.size ?? "").replace("x", " × ")}
          />
        }
        historyActions={
          <HistoryActions
            count={history.entries.length}
            onClear={() => void history.clear()}
          >
            <Button size="xs" variant="ghost" asChild>
              <a href="#/studio/works">
                <LayoutGrid className="size-4" />
                {t("studio.section.works")}
              </a>
            </Button>
          </HistoryActions>
        }
      >
        <ResultSlot
          testId="image-result"
          minH="min-h-[28rem]"
          busy={run.busy}
          held={wait.paused}
          filled={!!current}
          onCancel={run.cancel}
          onRetry={() => void go(last.current)}
          error={run.error}
          cancelled={run.cancelled}
          status={
            wait.paused
              ? t("studio.canWaitPaused")
              : progress && progress.total
                ? t("studio.image.step", {
                    step: progress.step,
                    total: progress.total,
                  })
                : models.find((m) => m.id === model)?.loaded === false
                  ? t("studio.loadingModel")
                  : t("studio.working")
          }
          progress={
            <div className="flex w-full flex-col items-center gap-3">
              <Progress
                className="w-full max-w-xs"
                value={percent ?? (wait.paused ? 0 : undefined)}
                indeterminate={percent === undefined && !wait.paused}
                label={t("studio.progress")}
              />
              {preview && (
                <div className="w-full opacity-80">
                  <ImagePreview
                    src={preview}
                    alt={t("studio.image.previewAlt")}
                    maxHeight="20rem"
                  />
                </div>
              )}
            </div>
          }
        >
          {!run.busy && current ? (
            <div className="space-y-3">
              {results.length > 1 && (
                <MediaGallery
                  viewToggle={false}
                  labels={galleryLabels()}
                  items={results.map((e, i) => ({
                    id: e.id,
                    url: urls[e.id] ?? "",
                    prompt: `${i + 1}`,
                  }))}
                  onPreview={(item) => setPicked(item.id)}
                />
              )}
              <div data-testid="image-shown">
                <MediaInspector
                  src={urls[current.id] ?? ""}
                  alt={current.title}
                  labels={{
                    preview: t("studio.image.result"),
                    result: t("studio.image.info"),
                  }}
                  caption={info(current)}
                  result={
                    <div className="space-y-3">
                      <p className="m-0 whitespace-pre-wrap">{current.title}</p>
                      {typeof current.meta.negative === "string" && (
                        <p className="m-0 text-muted-foreground">
                          {t("studio.image.negative")}: {current.meta.negative}
                        </p>
                      )}
                      <p className="m-0 text-muted-foreground">
                        {current.model}
                      </p>
                      <div className="flex flex-wrap gap-2">
                        <Button
                          size="sm"
                          variant="outline"
                          onClick={() => setViewing(true)}
                        >
                          <Maximize2 className="size-4" />
                          {t("studio.view")}
                        </Button>
                        <Button
                          size="sm"
                          variant="outline"
                          disabled={refs.length >= maxRefs}
                          disabledReason={
                            refs.length >= maxRefs
                              ? t("studio.image.refsFull")
                              : undefined
                          }
                          onClick={() =>
                            current.blob && addRefs([current.blob])
                          }
                        >
                          <ImagePlus className="size-4" />
                          {t("studio.image.useRef")}
                        </Button>
                        {current.meta.upscale === undefined && (
                          <>
                            <Button
                              size="sm"
                              variant="outline"
                              disabled={!model}
                              onClick={() => void go(current)}
                            >
                              <Shuffle className="size-4" />
                              {t("studio.image.variation")}
                            </Button>
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={() => reuse(current)}
                            >
                              <RotateCcw className="size-4" />
                              {t("studio.reuse")}
                            </Button>
                          </>
                        )}
                        <Button
                          size="sm"
                          variant="outline"
                          onClick={() => download(current)}
                        >
                          <Download className="size-4" />
                          {t("studio.download")}
                        </Button>
                        {urls[current.id] && (
                          <ContinueMenu
                            connection={connection}
                            engine={engine}
                            here="image"
                            subject={{
                              kind: "image",
                              url: urls[current.id],
                              name: `${current.id}.png`,
                            }}
                          />
                        )}
                        <Button
                          size="sm"
                          variant="outline"
                          aria-pressed={current.meta.favorite === true}
                          onClick={() =>
                            void history.update({
                              ...current,
                              meta: {
                                ...current.meta,
                                favorite: current.meta.favorite !== true,
                              },
                            })
                          }
                        >
                          <Heart
                            className={
                              current.meta.favorite
                                ? "size-4 fill-current"
                                : "size-4"
                            }
                          />
                          {t(
                            current.meta.favorite
                              ? "studio.unfavorite"
                              : "studio.favorite",
                          )}
                        </Button>
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => void drop(current.id)}
                        >
                          <Trash2 className="size-4" />
                          {t("studio.delete")}
                        </Button>
                      </div>
                    </div>
                  }
                />
              </div>
            </div>
          ) : (
            !run.busy &&
            !run.error &&
            !run.cancelled && (
              <MediaEmptyState
                icon={ImageIcon}
                title={t("studio.image.emptyTitle")}
                description={t("studio.image.empty")}
              />
            )
          )}
        </ResultSlot>
      </StudioLayout>
      {viewing && current && (
        <Suspense fallback={null}>
          <Lightbox
            isOpen
            src={urls[current.id] ?? ""}
            alt={current.title}
            caption={current.title}
            onClose={() => setViewing(false)}
            download={() => download(current)}
            downloadName={`yunshu-${current.id}.png`}
          />
        </Suspense>
      )}
    </>
  );
}
