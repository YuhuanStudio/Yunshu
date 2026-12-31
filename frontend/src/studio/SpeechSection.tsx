import { playerLabels } from "../copy-labels.ts";
import { defaultVoice } from "../default-models.ts";
import { useEffect, useRef, useState } from "react";
import {
  AudioPlayer,
  MediaEmptyState,
  Waveform,
} from "@yuhuanowo/yunui/patterns";
import {
  Button,
  IconButton,
  Picker,
  Input,
  SegmentedTray,
  Slider,
  Switch,
  Textarea,
  Field,
} from "@yuhuanowo/yunui";
import { AudioLines, Plus, Volume2 } from "lucide-react";
import type { Connection } from "../api";
import { t } from "../i18n/index.ts";
import { saveBlob } from "../save-blob";
import type { Engine } from "../ui";
import {
  MediaHistory,
  SeedField,
  ResultSlot,
  StudioLayout,
  StudioModelField,
  ensureLoaded,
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
import { StreamPlayer, blobPeaks } from "./studio-audio";
import {
  floatToWav,
  parseVoices,
  pcm16ToFloat,
  peaks,
  voiceLabel,
} from "./studio-lib";
import { getJson, postBlob, postStream } from "./studio-net";
import { VoiceCloneDialog } from "./VoiceClone";

const BARS = 120;

export function SpeechSection({
  connection,
  engine,
}: {
  connection: Connection;
  engine: Engine;
}) {
  const models = useServing(connection, engine, "speak");
  const [model, setModel] = useChosenModel(models, connection.baseUrl, "speak");
  const [text, setText] = useState("");
  const [voices, setVoices] = useState<ReturnType<typeof parseVoices>>([]);
  const [voice, setVoice] = useState("");
  const [speed, setSpeed] = useState(1);
  const [instruct, setInstruct] = useState("");
  const [language, setLanguage] = useState("");
  const [seed, setSeed] = useState("");
  const [format, setFormat] = useState<"wav" | "mp3">("wav");
  const [stream, setStream] = useState(true);
  const [clone, setClone] = useState(false);
  const [result, setResult] = useState<{
    blob: Blob;
    url: string;
    peaks: number[];
    duration: number;
    title: string;
  } | null>(null);
  const [livePeaks, setLivePeaks] = useState<number[]>([]);
  const player = useRef<StreamPlayer | null>(null);
  const run = useRun();
  const wait = useCanWait(connection, run.busy);
  const history = useStudioHistory("speech");
  const resultRef = useRef(result);
  resultRef.current = result;

  useHandoff("speech", (h) => setText(h.text));

  const loadVoices = () =>
    getJson<unknown>(connection, "/audio/voices")
      .then((p) => {
        const v = parseVoices(p);
        setVoices(v);
        const kept = defaultVoice(connection.baseUrl, v).voice;
        setVoice((cur) => (v.some((x) => x.id === cur) ? cur : (kept ?? "")));
      })
      .catch(() => setVoices([]));
  useEffect(() => {
    void loadVoices();
  }, [connection, model]);
  useEffect(
    () => () => {
      player.current?.stop();
      if (resultRef.current) URL.revokeObjectURL(resultRef.current.url);
    },
    [],
  );

  const selected = voices.find((v) => v.id === voice);
  const body = (input: string) => ({
    model,
    input,
    voice: selected?.custom ? { id: voice } : voice || undefined,
    speed,
    ...(instruct.trim() ? { instruct: instruct.trim() } : {}),
    ...(language.trim() ? { language: language.trim() } : {}),
    ...(seed.trim() ? { seed: Number(seed) } : {}),
  });

  async function show(
    blob: Blob,
    title: string,
    known?: { peaks: number[]; duration: number },
  ) {
    const p = known ?? (await blobPeaks(blob, BARS));
    if (resultRef.current) URL.revokeObjectURL(resultRef.current.url);
    setResult({
      blob,
      url: URL.createObjectURL(blob),
      peaks: p.peaks,
      duration: p.duration,
      title,
    });
    await history.add({
      title,
      model,
      meta: { voice, speed, format: blob.type },
      blob,
    });
  }

  const go = () =>
    run.start(async (signal) => {
      setLivePeaks([]);
      await ensureLoaded(connection, models, model, signal);
      if (stream) {
        const sp = new StreamPlayer(24000);
        player.current?.stop();
        player.current = sp;
        const chunks: Float32Array[] = [];
        let rate = 24000;
        let err = "";
        try {
          await postStream(
            connection,
            "/audio/speech/stream",
            body(text),
            (e) => {
              if (e.done) return;
              const d = e.data as {
                type?: string;
                sample_rate?: number;
                audio?: string;
                error?: { message?: string };
              };
              if (d.error) err = d.error.message ?? "";
              else if (d.type === "header" && d.sample_rate) {
                rate = d.sample_rate;
                sp.setRate(rate);
              } else if (d.type === "audio" && d.audio) {
                const f = pcm16ToFloat(d.audio);
                chunks.push(f);
                sp.push(f);
                setLivePeaks((p) => [...p, ...peaks(f, 8)].slice(-BARS));
              }
            },
            signal,
            wait.headers(),
          );
        } finally {
          // let what is queued finish unless the user cancelled
          if (signal.aborted) sp.stop();
        }
        if (err) throw new Error(err);
        if (chunks.length) {
          const all = new Float32Array(
            chunks.reduce((n, c) => n + c.length, 0),
          );
          let o = 0;
          for (const c of chunks) {
            all.set(c, o);
            o += c.length;
          }
          await show(floatToWav(chunks, rate), text, {
            peaks: peaks(all, BARS),
            duration: all.length / rate,
          });
        }
        return;
      }
      const blob = await postBlob(
        connection,
        "/audio/speech",
        {
          json: { ...body(text), response_format: format },
          headers: wait.headers(),
        },
        signal,
      );
      await show(blob, text);
    }, t("studio.speech.failed"));

  async function preview() {
    await run.start(async (signal) => {
      await ensureLoaded(connection, models, model, signal);
      const blob = await postBlob(
        connection,
        "/audio/speech",
        {
          json: {
            ...body(t("studio.speech.previewText")),
            response_format: "wav",
          },
        },
        signal,
      );
      const url = URL.createObjectURL(blob);
      const a = new Audio(url);
      a.onended = () => URL.revokeObjectURL(url);
      await a.play();
    }, t("studio.speech.failed"));
  }

  const action = (
    <Button
      className="w-full"
      disabled={!model || !text.trim() || run.busy}
      disabledReason={
        run.busy
          ? undefined
          : !model
            ? t("studio.noModel")
            : !text.trim()
              ? t("studio.why.text")
              : undefined
      }
      onClick={() => void go()}
      data-testid="speech-go"
    >
      {t("studio.speech.run")}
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
      <Field label={t("studio.speech.text")}>
        <Textarea
          autoGrow
          maxRows={16}
          rows={4}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={t("studio.speech.placeholder")}
          data-testid="speech-text"
        />
      </Field>
      <Field label={t("studio.speech.voice")}>
        <div className="flex gap-1">
          <div className="min-w-0 flex-1" data-testid="speech-voice">
            <Picker
              className="w-full"
              aria-label={t("studio.speech.voice")}
              value={voice}
              onChange={(v: string) => setVoice(v)}
              options={voices.map((v) => ({
                value: v.id,
                label: voiceLabel(v),
                description: v.custom ? v.id : undefined,
                group: v.custom
                  ? t("studio.speech.cloned")
                  : t("studio.speech.builtIn"),
              }))}
              labels={{
                placeholder: t("studio.speech.noVoices"),
                search: t("studio.speech.findVoice"),
                noResults: t("studio.speech.noVoices"),
                clearSearch: t("studio.speech.clearSearch"),
              }}
            />
          </div>
          <IconButton
            label={t("studio.speech.preview")}
            icon={<Volume2 />}
            disabled={!voice || !model || run.busy}
            onClick={() => void preview()}
          />
          <IconButton
            label={t("studio.clone.title")}
            icon={<Plus />}
            onClick={() => setClone(true)}
            data-testid="clone-open"
          />
        </div>
      </Field>
      <Field label={t("studio.speech.speed", { x: speed.toFixed(2) })}>
        <Slider
          min={0.5}
          max={2}
          step={0.05}
          value={[speed]}
          onValueChange={(v) => setSpeed(v[0] ?? 1)}
          label={t("studio.speech.speed", { x: speed.toFixed(2) })}
        />
      </Field>
      <MoreSettings testId="speech-advanced">
        <Field
          label={t("studio.speech.instruct")}
          hint={t("studio.speech.instructHint")}
        >
          <Input
            value={instruct}
            onChange={(e) => setInstruct(e.target.value)}
          />
        </Field>
        <div>
          <Field label={t("studio.speech.language")}>
            <Input
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              placeholder={t("studio.engineDefault")}
            />
          </Field>
        </div>
        <Field label={t("studio.seed")}>
          <SeedField value={seed} onChange={setSeed} />
        </Field>
        <Field
          layout="row"
          label={t("studio.speech.stream")}
          hint={t("studio.speech.streamHint")}
        >
          <Switch checked={stream} onCheckedChange={setStream} />
        </Field>
        {!stream && (
          <Field label={t("studio.speech.format")}>
            <SegmentedTray
              aria-label={t("studio.speech.format")}
              value={format}
              onChange={setFormat}
              options={[
                { value: "wav", label: "WAV" },
                { value: "mp3", label: "MP3" },
              ]}
            />
          </Field>
        )}
        <CanWaitSwitch wait={wait} />
      </MoreSettings>
    </>
  );

  return (
    <>
      <StudioLayout
        controls={controls}
        action={action}
        empty={!run.busy && !result && !run.error && !run.cancelled}
        history={
          <MediaHistory
            entries={history.entries}
            onOpen={(e) => {
              setText(e.title);
              if (typeof e.meta.speed === "number") setSpeed(e.meta.speed);
              const v = e.meta.voice;
              if (typeof v === "string" && voices.some((x) => x.id === v))
                setVoice(v);
            }}
            onRemove={(id) => void history.remove(id)}
            onDownload={(e) =>
              e.blob &&
              saveBlob(
                `yunshu-${e.id}.${e.blob.type.includes("mpeg") ? "mp3" : "wav"}`,
                e.blob,
              )
            }
            meta={(e) => {
              const v = voices.find((x) => x.id === e.meta.voice);
              return [
                v ? voiceLabel(v) : String(e.meta.voice ?? ""),
                typeof e.meta.speed === "number" ? `${e.meta.speed}×` : "",
              ]
                .filter(Boolean)
                .join(" · ");
            }}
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
          testId="speech-result"
          minH="min-h-64"
          busy={run.busy}
          held={wait.paused}
          filled={!!result}
          onCancel={() => {
            player.current?.stop();
            run.cancel();
          }}
          onRetry={() => void go()}
          error={run.error}
          cancelled={run.cancelled}
          status={
            wait.paused
              ? t("studio.canWaitPaused")
              : models.find((m) => m.id === model)?.loaded === false
                ? t("studio.loadingModel")
                : stream
                  ? t("studio.speech.streaming")
                  : t("studio.working")
          }
          progress={
            livePeaks.length ? (
              <Waveform
                className="w-full"
                peaks={livePeaks}
                progress={1}
                label={t("studio.speech.wave")}
              />
            ) : null
          }
        >
          {!run.busy &&
            (result ? (
              <div className="w-full space-y-2">
                <AudioPlayer
                  src={result.url}
                  title={result.title.slice(0, 80)}
                  // the loudest moment is full height, as in the live waveform
                  peaks={result.peaks.map(
                    (p) => p / Math.max(...result.peaks, 1e-6),
                  )}
                  downloadName={`yunshu-speech.${result.blob.type.includes("mpeg") ? "mp3" : "wav"}`}
                  labels={{
                    ...playerLabels(),
                    play: t("studio.play"),
                    pause: t("studio.pause"),
                    seek: t("studio.speech.wave"),
                    download: t("studio.download"),
                    error: t("studio.failed"),
                  }}
                />
                <ContinueMenu
                  connection={connection}
                  engine={engine}
                  here="speech"
                  subject={{
                    kind: "audio",
                    url: result.url,
                    name: `yunshu-speech.${result.blob.type.includes("mpeg") ? "mp3" : "wav"}`,
                  }}
                />
              </div>
            ) : (
              !run.error &&
              !run.cancelled && (
                <MediaEmptyState
                  icon={AudioLines}
                  title={t("studio.speech.emptyTitle")}
                  description={t("studio.speech.empty")}
                />
              )
            ))}
        </ResultSlot>
      </StudioLayout>
      <VoiceCloneDialog
        open={clone}
        onClose={() => setClone(false)}
        connection={connection}
        onCreated={(id) => void loadVoices().then(() => setVoice(id))}
      />
    </>
  );
}
