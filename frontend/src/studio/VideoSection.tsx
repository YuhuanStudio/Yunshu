import { useEffect, useRef, useState } from "react";
import {
  Button,
  Card,
  NumberInput,
  Progress,
  SegmentedTray,
  Slider,
  Switch,
  Textarea,
  Field,
  IconButton,
  confirm,
} from "@yuhuanowo/yunui";
import { MediaEmptyState } from "@yuhuanowo/yunui/patterns";
import {
  Clapperboard,
  Download,
  Heart,
  LayoutGrid,
  RotateCcw,
  Trash2,
  X,
} from "lucide-react";
import { setRequestClass, type Connection } from "../api";
import { t } from "../i18n/index.ts";
import { saveBlob } from "../save-blob";
import type { Engine } from "../ui";
import {
  RunState,
  SeedField,
  StudioLayout,
  StudioModelField,
  errText,
  ensureLoaded,
  useBlobUrls,
  useChosenModel,
  useRun,
  useStudioHistory,
  useServing,
  MoreSettings,
  HistoryActions,
} from "./studio-parts";
import { CanWaitSwitch, standsStill, useCanWait } from "./can-wait";
import { clock, etaSeconds, parseVideoJob } from "./studio-lib";
import { deleteJson, getBlob, getJson, postJson } from "./studio-net";
import { studioHistory, type StudioEntry } from "./studio-history";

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
export function VideoSection({
  connection,
  engine,
}: {
  connection: Connection;
  engine: Engine;
}) {
  const models = useServing(connection, engine, "video");
  const [model, setModel] = useChosenModel(models, connection.baseUrl, "video");
  const [prompt, setPrompt] = useState("");
  const [seconds, setSeconds] = useState(5);
  const [size, setSize] = useState(SIZES[0]);
  const [steps, setSteps] = useState("");
  const [seed, setSeed] = useState("");
  const [turbo, setTurbo] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  // jobs made since the page opened are results; the ones from before are history
  const [opened] = useState(() => Date.now());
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
    let asking = false;
    /** Write news of a job onto what is kept of it now: it may have been stopped or deleted since the question. */
    const note = async (id: string, news: Partial<JobMeta>, blob?: Blob) => {
      const now = (await studioHistory().list("video")).find(
        (x) => x.id === id,
      );
      if (!live || !now || !ACTIVE.has(metaOf(now).status)) return;
      await history.update({
        ...now,
        ...(blob ? { blob } : {}),
        meta: { ...metaOf(now), ...news },
      });
    };
    const tick = async () => {
      setNow(Date.now());
      if (asking) return;
      asking = true;
      try {
        await askAll();
      } finally {
        asking = false;
      }
    };
    const askAll = async () => {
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
          const j = parseVideoJob(
            await getJson<unknown>(
              connection,
              `/videos/${encodeURIComponent(m.jobId)}`,
            ),
          );
          if (!live) return;
          if (j.status === "completed") {
            const blob = await getBlob(
              connection,
              `/videos/${encodeURIComponent(m.jobId)}/content`,
            );
            await note(e.id, { status: "completed", progress: 100 }, blob);
          } else if (j.status === "failed") {
            await note(e.id, { status: "failed", error: j.error ?? "" });
          } else if (j.status !== m.status || j.progress !== m.progress) {
            await note(e.id, { status: j.status, progress: j.progress });
          }
        } catch (err) {
          const gone =
            err instanceof Error &&
            "status" in err &&
            (err as { status?: number }).status === 404;
          if (gone)
            await note(e.id, {
              status: "failed",
              error: t("studio.video.gone"),
            });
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

  /** The settings a run is made of; a failed one is sent again with its own. */
  type Order = Pick<
    JobMeta,
    "seconds" | "size" | "turbo" | "steps" | "seed"
  > & { prompt: string; model: string };
  const lastOrder = useRef<Order | undefined>(undefined);
  const submit = (order?: Order) =>
    run.start(async (signal) => {
      const of: Order = order ?? {
        prompt,
        model,
        seconds,
        size,
        turbo,
        steps: steps.trim() ? Number(steps) : undefined,
        seed: seed.trim() ? Number(seed) : undefined,
      };
      lastOrder.current = of;
      await ensureLoaded(connection, models, of.model, signal);
      signal.throwIfAborted();
      const body = {
        model: of.model,
        prompt: of.prompt,
        seconds: of.seconds,
        size: of.size,
        turbo: of.turbo,
        ...(of.steps !== undefined ? { num_inference_steps: of.steps } : {}),
        ...(of.seed !== undefined ? { seed: of.seed } : {}),
      };
      const j = parseVideoJob(
        await postJson<unknown>(connection, "/videos", {
          json: body,
          headers: wait.headers(),
        }),
      );
      // the order went out whole: broken off, the engine would make the film and nobody could stop it
      if (signal.aborted) {
        await deleteJson(connection, `/videos/${encodeURIComponent(j.id)}`);
        signal.throwIfAborted();
      }
      const kept = await history.add({
        title: of.prompt,
        model: of.model,
        meta: {
          jobId: j.id,
          status: j.status,
          progress: j.progress,
          seconds: of.seconds,
          size: of.size,
          turbo: of.turbo,
          steps: of.steps,
          seed: of.seed,
          startedAt: Date.now(),
          waits: wait.on,
        } satisfies JobMeta,
        blob: null,
      });
      // cancelled while the job was being written down
      if (signal.aborted && kept) await stopJob(kept);
    }, t("studio.video.failed"));

  async function setWaits(e: StudioEntry, waits: boolean) {
    try {
      await setRequestClass(
        connection,
        metaOf(e).jobId,
        waits ? "background" : "interactive",
      );
    } catch (err) {
      run.setError({ message: errText(err) || t("studio.canWaitFailed") });
      return;
    }
    await history.update({ ...e, meta: { ...metaOf(e), waits } });
  }
  async function stopJob(e: StudioEntry) {
    try {
      await deleteJson(
        connection,
        `/videos/${encodeURIComponent(metaOf(e).jobId)}`,
      );
    } catch (err) {
      run.setError({ message: errText(err) || t("studio.video.failed") });
    }
    await history.update({
      ...e,
      meta: { ...metaOf(e), status: "failed", error: t("studio.cancelled") },
    });
  }
  async function discard(e: StudioEntry) {
    if (ACTIVE.has(metaOf(e).status))
      await deleteJson(
        connection,
        `/videos/${encodeURIComponent(metaOf(e).jobId)}`,
      ).catch(() => {});
    await history.remove(e.id);
  }

  const askDiscard = async (e: StudioEntry) => {
    const sure = await confirm({
      variant: "danger",
      title: t("studio.deleteTitle"),
      message: e.title,
      confirmText: t("studio.delete"),
      cancelText: t("studio.cancel"),
    });
    if (sure) await discard(e);
  };

  const action = (
    <Button
      className="w-full"
      disabled={!model || !prompt.trim() || run.busy}
      onClick={() => void submit()}
      data-testid="video-go"
    >
      {t("studio.video.run")}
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
      <Field label={t("studio.video.prompt")}>
        <Textarea
          autoGrow
          maxRows={16}
          rows={5}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder={t("studio.video.placeholder")}
          data-testid="video-prompt"
        />
      </Field>
      <Field label={t("studio.video.seconds", { s: seconds })}>
        <Slider
          min={5}
          max={15}
          step={1}
          value={[seconds]}
          onValueChange={(v) => setSeconds(v[0] ?? 5)}
          label={t("studio.video.seconds", { s: seconds })}
        />
      </Field>
      <Field label={t("studio.image.size")}>
        <SegmentedTray
          aria-label={t("studio.image.size")}
          value={size}
          onChange={setSize}
          options={SIZES.map((s) => ({
            value: s,
            label: s.replace("x", " × "),
          }))}
        />
      </Field>
      <Field
        layout="row"
        label={t("studio.video.turbo")}
        hint={t("studio.video.turboHint")}
      >
        <Switch checked={turbo} onCheckedChange={setTurbo} />
      </Field>
      <MoreSettings>
        <div className="grid grid-cols-2 gap-3">
          <Field label={t("studio.steps")}>
            <NumberInput
              allowEmpty
              steppers={false}
              min={1}
              max={100}
              value={steps === "" ? undefined : Number(steps)}
              onChange={(v) => setSteps(v === undefined ? "" : String(v))}
              placeholder={t("studio.engineDefault")}
              disabled={turbo}
            />
          </Field>
        </div>
        <Field label={t("studio.seed")}>
          <SeedField value={seed} onChange={setSeed} />
        </Field>
        <CanWaitSwitch wait={wait} />
      </MoreSettings>
    </>
  );

  const current = (e: StudioEntry) => {
    const m = metaOf(e);
    return ACTIVE.has(m.status) || m.startedAt >= opened;
  };
  const fresh = history.entries.filter(current);
  const older = history.entries.filter((e) => !current(e));
  const job = (e: StudioEntry) => {
    const m = metaOf(e);
    const active = ACTIVE.has(m.status);
    const held = active && !!m.waits && paused.has(m.jobId);
    const elapsed = (now - m.startedAt) / 1000;
    const eta = etaSeconds(elapsed, m.progress);
    return (
      <Card
        key={e.id}
        data-testid="video-job"
        data-status={m.status}
        data-progress={Math.round(m.progress)}
      >
        <div className="space-y-2 p-3">
          <div className="flex items-start justify-between gap-2">
            <p className="line-clamp-2 text-sm">{e.title}</p>
            <span className="flex shrink-0 gap-1">
              {active && (
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => void setWaits(e, !m.waits)}
                  data-testid="video-can-wait"
                >
                  {t(m.waits ? "studio.wantNow" : "studio.letWait")}
                </Button>
              )}
              {active ? (
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => void stopJob(e)}
                  data-testid="studio-cancel"
                >
                  <X className="size-4" />
                  {t("studio.cancel")}
                </Button>
              ) : (
                <>
                  <IconButton
                    size="sm"
                    label={t("studio.video.again")}
                    icon={<RotateCcw />}
                    onClick={() => {
                      setPrompt(e.title);
                      setSeconds(m.seconds);
                      setSize(m.size);
                      setTurbo(m.turbo);
                      setSeed(m.seed === undefined ? "" : String(m.seed));
                      setSteps(m.steps === undefined ? "" : String(m.steps));
                    }}
                  />
                  {e.blob && (
                    <>
                      <IconButton
                        size="sm"
                        label={t("studio.download")}
                        icon={<Download />}
                        onClick={() =>
                          saveBlob(`yunshu-${m.jobId}.mp4`, e.blob as Blob)
                        }
                      />
                      <IconButton
                        size="sm"
                        label={t(
                          e.meta.favorite
                            ? "studio.unfavorite"
                            : "studio.favorite",
                        )}
                        pressed={e.meta.favorite === true}
                        icon={
                          <Heart
                            className={
                              e.meta.favorite ? "fill-current" : undefined
                            }
                          />
                        }
                        onClick={() =>
                          void history.update({
                            ...e,
                            meta: {
                              ...e.meta,
                              favorite: e.meta.favorite !== true,
                            },
                          })
                        }
                      />
                    </>
                  )}
                  <IconButton
                    size="sm"
                    label={t("studio.delete")}
                    icon={<Trash2 />}
                    onClick={() => void askDiscard(e)}
                  />
                </>
              )}
            </span>
          </div>
          <p className="text-xs text-muted-foreground">
            {e.model} · {m.size.replace("x", " × ")} · {m.seconds} s
            {m.turbo ? ` · ${t("studio.video.turboShort")}` : ""}
            {typeof m.seed === "number"
              ? ` · ${t("studio.seedIs", { n: m.seed })}`
              : ""}
          </p>
          {active && (
            <div className="space-y-1">
              <Progress
                value={m.progress}
                indeterminate={m.progress <= 0 && !held}
                label={t("studio.progress")}
              />
              <p className="text-xs tabular-nums text-muted-foreground">
                {held
                  ? t("studio.canWaitPaused")
                  : m.status === "queued"
                    ? t("studio.video.waiting")
                    : m.progress <= 0
                      ? t("studio.video.preparing")
                      : t("studio.video.percent", {
                          p: Math.round(m.progress),
                        })}
                {" · "}
                {t("studio.video.elapsed", { t: clock(elapsed) })}
                {eta != null && !held
                  ? ` · ${t("studio.video.left", { t: clock(eta) })}`
                  : ""}
              </p>
            </div>
          )}
          {m.status === "failed" && (
            <RunState
              busy={false}
              error={{ message: m.error || t("studio.video.failed") }}
              onRetry={() =>
                void submit({ ...m, prompt: e.title, model: e.model })
              }
            />
          )}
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
        </div>
      </Card>
    );
  };

  return (
    <StudioLayout
      controls={controls}
      action={action}
      empty={!fresh.length && !run.busy && !run.error && !run.cancelled}
      history={
        older.length > 0 ? (
          <div className="space-y-3">{older.map(job)}</div>
        ) : undefined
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
      <div className="space-y-3" data-testid="video-queue">
        <h3 className="text-sm font-medium">{t("studio.video.queue")}</h3>
        <RunState
          busy={run.busy}
          error={run.error}
          cancelled={run.cancelled}
          onCancel={run.cancel}
          onRetry={() => void submit(lastOrder.current)}
          status={
            models.find((m) => m.id === model)?.loaded === false
              ? t("studio.loadingModel")
              : t("studio.working")
          }
        />
        {history.entries.length === 0 &&
          !run.busy &&
          !run.error &&
          !run.cancelled && (
            <Card className="grid min-h-80 place-items-center">
              <div className="p-4">
                <MediaEmptyState
                  icon={Clapperboard}
                  title={t("studio.video.emptyTitle")}
                  description={t("studio.video.empty")}
                />
              </div>
            </Card>
          )}
        {fresh.map(job)}
      </div>
    </StudioLayout>
  );
}
