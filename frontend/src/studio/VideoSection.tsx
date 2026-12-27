import { useEffect, useRef, useState } from "react";
import {
  Button,
  Card,
  Input,
  Progress,
  SegmentedTray,
  Slider,
  Switch,
  Textarea,
  Field,
} from "@yuhuanowo/yunui";
import { Download, RotateCcw, Trash2, X } from "lucide-react";
import { setRequestClass, type Connection } from "../api";
import { t } from "../i18n/index.ts";
import { saveBlob } from "../save-blob";
import type { Engine } from "../ui";
import { KINDS, StudioLayout, StudioModelField, errText, ensureLoaded, useBlobUrls, useChosenModel, useRun, useStudioHistory, useStudioModels } from "./studio-parts";
import { CanWaitSwitch, standsStill, useCanWait } from "./can-wait";
import { clock, etaSeconds, parseVideoJob } from "./studio-lib";
import { deleteJson, getBlob, getJson, postJson } from "./studio-net";
import type { StudioEntry } from "./studio-history";

const SIZES = ["768x448", "448x768", "512x512"];
const ACTIVE = new Set(["queued", "in_progress"]);

type JobMeta = {
  jobId: string;
  status: string;
  progress: number;
  seconds: number;
  size: string;
  turbo: boolean;
  seed?: number;
  steps?: number;
  error?: string | null;
  startedAt: number;
  /** The user said it can wait. */
  waits?: boolean;
};
const metaOf = (e: StudioEntry) => e.meta as unknown as JobMeta;

/**
 * Text to video with sound. A job runs on the engine for minutes, so the queue lives in the browser history (the
 * job id, its settings and, once done, the clip) and is reconciled with `GET /v1/videos/{id}` on every poll and on
 * reload. Remix is not offered: the route answers 501 for this model.
 */
export function VideoSection({ connection, engine }: { connection: Connection; engine: Engine }) {
  const models = useStudioModels(engine, KINDS.video);
  const [model, setModel] = useChosenModel(models);
  const [prompt, setPrompt] = useState("");
  const [seconds, setSeconds] = useState(5);
  const [size, setSize] = useState(SIZES[0]);
  const [steps, setSteps] = useState("");
  const [seed, setSeed] = useState("");
  const [turbo, setTurbo] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  const [playing, setPlaying] = useState<string | null>(null);
  const run = useRun();
  const wait = useCanWait(connection, run.busy);
  const [paused, setPaused] = useState<ReadonlySet<string>>(new Set());
  const history = useStudioHistory("video");
  const urls = useBlobUrls(history.entries);
  const entriesRef = useRef(history.entries);
  entriesRef.current = history.entries;

  // Poll every job still running on the engine; finished ones are fetched once and kept as a blob.
  useEffect(() => {
    let live = true;
    const tick = async () => {
      setNow(Date.now());
      for (const e of entriesRef.current) {
        const m = metaOf(e);
        if (!ACTIVE.has(m.status)) continue;
        if (m.waits) {
          const still = await standsStill(connection, m.jobId);
          if (!live) return;
          setPaused((p) => {
            if (p.has(m.jobId) === still) return p;
            const next = new Set(p);
            if (still) next.add(m.jobId);
            else next.delete(m.jobId);
            return next;
          });
        }
        try {
          const j = parseVideoJob(await getJson<unknown>(connection, `/videos/${encodeURIComponent(m.jobId)}`));
          if (!live) return;
          if (j.status === "completed") {
            const blob = await getBlob(connection, `/videos/${encodeURIComponent(m.jobId)}/content`);
            await history.update({ ...e, blob, meta: { ...m, status: "completed", progress: 100 } });
          } else if (j.status === "failed") {
            await history.update({ ...e, meta: { ...m, status: "failed", error: j.error ?? "" } });
          } else if (j.status !== m.status || j.progress !== m.progress) {
            await history.update({ ...e, meta: { ...m, status: j.status, progress: j.progress } });
          }
        } catch (err) {
          const gone = err instanceof Error && "status" in err && (err as { status?: number }).status === 404;
          if (gone && live) await history.update({ ...e, meta: { ...m, status: "failed", error: t("studio.video.gone") } });
        }
      }
    };
    const id = window.setInterval(() => void tick(), 2000);
    void tick();
    return () => {
      live = false;
      window.clearInterval(id);
    };
  }, [connection, history.entries.length]);

  const submit = () =>
    run.start(async (signal) => {
      await ensureLoaded(connection, models, model, signal);
      const body = {
        model,
        prompt,
        seconds,
        size,
        turbo,
        ...(steps.trim() ? { num_inference_steps: Number(steps) } : {}),
        ...(seed.trim() ? { seed: Number(seed) } : {}),
      };
      const j = parseVideoJob(await postJson<unknown>(connection, "/videos", { json: body, headers: wait.headers() }, signal));
      await history.add({
        title: prompt,
        model,
        meta: { jobId: j.id, status: j.status, progress: j.progress, seconds, size, turbo, steps: body.num_inference_steps, seed: body.seed, startedAt: Date.now(), waits: wait.on } satisfies JobMeta,
        blob: null,
      });
    }, t("studio.video.failed"));

  async function setWaits(e: StudioEntry, waits: boolean) {
    try {
      await setRequestClass(connection, metaOf(e).jobId, waits ? "background" : "interactive");
    } catch (err) {
      run.setError({ message: errText(err) || t("studio.canWaitFailed") });
      return;
    }
    await history.update({ ...e, meta: { ...metaOf(e), waits } });
  }
  async function stopJob(e: StudioEntry) {
    try {
      await deleteJson(connection, `/videos/${encodeURIComponent(metaOf(e).jobId)}`);
    } catch (err) {
      run.setError({ message: errText(err) || t("studio.video.failed") });
    }
    await history.update({ ...e, meta: { ...metaOf(e), status: "failed", error: t("studio.cancelled") } });
  }
  async function discard(e: StudioEntry) {
    if (ACTIVE.has(metaOf(e).status)) await deleteJson(connection, `/videos/${encodeURIComponent(metaOf(e).jobId)}`).catch(() => {});
    await history.remove(e.id);
  }

  const controls = (
    <>
      <StudioModelField models={models} value={model} onChange={setModel} label={t("studio.model")} />
      <Field label={t("studio.video.prompt")}>
        <Textarea autoGrow maxRows={16} rows={5} value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder={t("studio.video.placeholder")} data-testid="video-prompt" />
      </Field>
      <Field label={t("studio.video.seconds", { s: seconds })}>
        <Slider min={5} max={15} step={1} value={[seconds]} onValueChange={(v) => setSeconds(v[0] ?? 5)} label={t("studio.video.seconds", { s: seconds })} />
      </Field>
      <Field label={t("studio.image.size")}>
        <SegmentedTray aria-label={t("studio.image.size")} value={size} onChange={setSize} options={SIZES.map((s) => ({ value: s, label: s.replace("x", " × ") }))} />
      </Field>
      <div className="grid grid-cols-2 gap-3">
        <Field label={t("studio.steps")}>
          <Input inputMode="numeric" value={steps} onChange={(e) => setSteps(e.target.value.replace(/\D/g, ""))} placeholder={t("studio.engineDefault")} disabled={turbo} />
        </Field>
        <Field label={t("studio.seed")}>
          <Input inputMode="numeric" value={seed} onChange={(e) => setSeed(e.target.value.replace(/\D/g, ""))} placeholder={t("studio.random")} />
        </Field>
      </div>
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-sm font-medium">{t("studio.video.turbo")}</p>
          <p className="text-xs text-muted-foreground">{t("studio.video.turboHint")}</p>
        </div>
        <Switch checked={turbo} onCheckedChange={setTurbo} label={t("studio.video.turbo")} />
      </div>
      <CanWaitSwitch wait={wait} />
      <Button className="w-full" disabled={!model || !prompt.trim() || run.busy} onClick={() => void submit()} data-testid="video-go">
        {t("studio.video.run")}
      </Button>
      {run.error && <p className="text-xs text-error">{run.error.message}</p>}
    </>
  );

  return (
    <StudioLayout controls={controls}>
      <div className="space-y-3" data-testid="video-queue">
        <h3 className="text-sm font-medium">{t("studio.video.queue")}</h3>
        {history.entries.length === 0 && (
          <Card className="grid min-h-80 place-items-center p-4">
            <p className="text-sm text-muted-foreground">{t("studio.video.empty")}</p>
          </Card>
        )}
        {history.entries.map((e) => {
          const m = metaOf(e);
          const active = ACTIVE.has(m.status);
          const held = active && !!m.waits && paused.has(m.jobId);
          const elapsed = (now - m.startedAt) / 1000;
          const eta = etaSeconds(elapsed, m.progress);
          return (
            <Card key={e.id} className="space-y-2 p-3" data-testid="video-job" data-status={m.status} data-progress={Math.round(m.progress)}>
              <div className="flex items-start justify-between gap-2">
                <p className="line-clamp-2 text-sm">{e.title}</p>
                <span className="flex shrink-0 gap-1">
                  {active && (
                    <Button size="sm" variant="outline" onClick={() => void setWaits(e, !m.waits)} data-testid="video-can-wait">
                      {t(m.waits ? "studio.wantNow" : "studio.letWait")}
                    </Button>
                  )}
                  {active ? (
                    <Button size="sm" variant="outline" onClick={() => void stopJob(e)} data-testid="studio-cancel">
                      <X className="size-4" />
                      {t("studio.cancel")}
                    </Button>
                  ) : (
                    <>
                      <Button size="icon" className="shrink-0" variant="ghost" aria-label={t("studio.video.again")} onClick={() => { setPrompt(e.title); setSeconds(m.seconds); setSize(m.size); setTurbo(m.turbo); }}>
                        <RotateCcw className="size-4" />
                      </Button>
                      {e.blob && (
                        <Button size="icon" className="shrink-0" variant="ghost" aria-label={t("studio.download")} onClick={() => saveBlob(`yunshu-${m.jobId}.mp4`, e.blob as Blob)}>
                          <Download className="size-4" />
                        </Button>
                      )}
                    </>
                  )}
                  {!active && (
                    <Button size="icon" className="shrink-0" variant="ghost" aria-label={t("studio.delete")} onClick={() => void discard(e)}>
                      <Trash2 className="size-4" />
                    </Button>
                  )}
                </span>
              </div>
              <p className="text-xs text-muted-foreground">
                {e.model} · {m.size.replace("x", " × ")} · {m.seconds} s{m.turbo ? ` · ${t("studio.video.turboShort")}` : ""}
              </p>
              {active && (
                <div className="space-y-1">
                  <Progress value={m.progress} indeterminate={m.progress <= 0 && !held} label={t("studio.progress")} />
                  <p className="text-xs tabular-nums text-muted-foreground">
                    {held ? t("studio.canWaitPaused") : m.status === "queued" ? t("studio.video.waiting") : m.progress <= 0 ? t("studio.video.preparing") : t("studio.video.percent", { p: Math.round(m.progress) })}
                    {" · "}
                    {t("studio.video.elapsed", { t: clock(elapsed) })}
                    {eta != null && !held ? ` · ${t("studio.video.left", { t: clock(eta) })}` : ""}
                  </p>
                </div>
              )}
              {m.status === "failed" && <p className="text-sm text-error">{m.error || t("studio.video.failed")}</p>}
              {m.status === "completed" && urls[e.id] && (
                <video
                  src={urls[e.id]}
                  controls
                  preload="metadata"
                  className="aspect-video w-full rounded-md bg-black"
                  onPlay={() => setPlaying(e.id)}
                  data-playing={playing === e.id ? "" : undefined}
                  data-testid="video-player"
                />
              )}
            </Card>
          );
        })}
        {history.entries.length > 0 && (
          <Button size="sm" variant="ghost" onClick={() => void history.clear()} data-testid="studio-clear">
            <Trash2 className="size-4" />
            {t("studio.clearHistory")}
          </Button>
        )}
      </div>
    </StudioLayout>
  );
}
