import { useEffect, useRef, useState } from "react";
import {
  Button,
  Input,
  SegmentedTray,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  Slider,
  Switch,
  Textarea,
} from "@yuhuanowo/yunui";
import { Download, Pause, Play, Plus, Volume2 } from "lucide-react";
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
  ensureLoaded,
  useBlobUrls,
  useChosenModel,
  useRun,
  useStudioHistory,
  useStudioModels,
} from "./studio-parts";
import { CanWaitSwitch, useCanWait } from "./can-wait";
import { StreamPlayer, Waveform, blobPeaks } from "./studio-audio";
import { floatToWav, parseVoices, pcm16ToFloat, peaks, voiceLabel } from "./studio-lib";
import { getJson, postBlob, postStream } from "./studio-net";
import { VoiceCloneDialog } from "./VoiceClone";

const BARS = 120;

export function SpeechSection({ connection, engine }: { connection: Connection; engine: Engine }) {
  const models = useStudioModels(engine, KINDS.speech);
  const [model, setModel] = useChosenModel(models);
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
  const [result, setResult] = useState<{ blob: Blob; url: string; peaks: number[]; duration: number } | null>(null);
  const [livePeaks, setLivePeaks] = useState<number[]>([]);
  const [progress, setProgress] = useState(0);
  const [playing, setPlaying] = useState(false);
  const audio = useRef<HTMLAudioElement | null>(null);
  const player = useRef<StreamPlayer | null>(null);
  const run = useRun();
  const wait = useCanWait(connection, run.busy);
  const history = useStudioHistory("speech");
  const urls = useBlobUrls(history.entries);
  const resultRef = useRef(result);
  resultRef.current = result;

  const loadVoices = () =>
    getJson<unknown>(connection, "/audio/voices")
      .then((p) => {
        const v = parseVoices(p);
        setVoices(v);
        setVoice((cur) => (v.some((x) => x.id === cur) ? cur : (v[0]?.id ?? "")));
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

  async function show(blob: Blob, title: string, known?: { peaks: number[]; duration: number }) {
    const p = known ?? (await blobPeaks(blob, BARS));
    if (resultRef.current) URL.revokeObjectURL(resultRef.current.url);
    setResult({ blob, url: URL.createObjectURL(blob), peaks: p.peaks, duration: p.duration });
    setProgress(0);
    await history.add({ title, model, meta: { voice, speed, format: blob.type }, blob });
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
              const d = e.data as { type?: string; sample_rate?: number; audio?: string; error?: { message?: string } };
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
          const all = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
          let o = 0;
          for (const c of chunks) {
            all.set(c, o);
            o += c.length;
          }
          await show(floatToWav(chunks, rate), text, { peaks: peaks(all, BARS), duration: all.length / rate });
        }
        return;
      }
      const blob = await postBlob(connection, "/audio/speech", { json: { ...body(text), response_format: format }, headers: wait.headers() }, signal);
      await show(blob, text);
    }, t("studio.speech.failed"));

  async function preview() {
    await run.start(async (signal) => {
      await ensureLoaded(connection, models, model, signal);
      const blob = await postBlob(connection, "/audio/speech", { json: { ...body(t("studio.speech.previewText")), response_format: "wav" } }, signal);
      const a = new Audio(URL.createObjectURL(blob));
      await a.play();
    }, t("studio.speech.failed"));
  }

  const toggle = () => {
    const a = audio.current;
    if (!a) return;
    if (a.paused) void a.play();
    else a.pause();
  };

  const controls = (
    <>
      <StudioModelField models={models} value={model} onChange={setModel} label={t("studio.model")} />
      <Field label={t("studio.speech.text")}>
        <Textarea
          rows={6}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={t("studio.speech.placeholder")}
          data-testid="speech-text"
        />
      </Field>
      <Field label={t("studio.speech.voice")}>
        <div className="flex gap-1">
          <Select value={voice} onValueChange={setVoice}>
            <SelectTrigger className="min-w-0 flex-1" aria-label={t("studio.speech.voice")} data-testid="speech-voice">
              <SelectValue placeholder={t("studio.speech.noVoices")} />
            </SelectTrigger>
            <SelectContent>
              {voices.map((v) => (
                <SelectItem key={v.id} value={v.id}>
                  {voiceLabel(v)}
                  {v.custom ? ` · ${t("studio.speech.cloned")}` : ""}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Button size="icon" variant="outline" aria-label={t("studio.speech.preview")} disabled={!voice || !model || run.busy} onClick={() => void preview()}>
            <Volume2 className="size-4" />
          </Button>
          <Button size="icon" variant="outline" aria-label={t("studio.clone.title")} onClick={() => setClone(true)} data-testid="clone-open">
            <Plus className="size-4" />
          </Button>
        </div>
      </Field>
      <Field label={t("studio.speech.speed", { x: speed.toFixed(2) })}>
        <Slider min={0.5} max={2} step={0.05} value={[speed]} onValueChange={(v) => setSpeed(v[0] ?? 1)} label={t("studio.speech.speed", { x: speed.toFixed(2) })} />
      </Field>
      <Field label={t("studio.speech.instruct")} hint={t("studio.speech.instructHint")}>
        <Input value={instruct} onChange={(e) => setInstruct(e.target.value)} />
      </Field>
      <div className="grid grid-cols-2 gap-3">
        <Field label={t("studio.speech.language")}>
          <Input value={language} onChange={(e) => setLanguage(e.target.value)} placeholder={t("studio.engineDefault")} />
        </Field>
        <Field label={t("studio.seed")}>
          <Input inputMode="numeric" value={seed} onChange={(e) => setSeed(e.target.value.replace(/\D/g, ""))} placeholder={t("studio.random")} />
        </Field>
      </div>
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-sm font-medium">{t("studio.speech.stream")}</p>
          <p className="text-xs text-muted-foreground">{t("studio.speech.streamHint")}</p>
        </div>
        <Switch checked={stream} onCheckedChange={setStream} label={t("studio.speech.stream")} />
      </div>
      {!stream && (
        <Field label={t("studio.speech.format")}>
          <SegmentedTray aria-label={t("studio.speech.format")} value={format} onChange={setFormat} options={[{ value: "wav", label: "WAV" }, { value: "mp3", label: "MP3" }]} />
        </Field>
      )}
      <CanWaitSwitch wait={wait} />
      <Button className="w-full" disabled={!model || !text.trim() || run.busy} onClick={() => void go()} data-testid="speech-go">
        {t("studio.speech.run")}
      </Button>
    </>
  );

  const bars = run.busy ? livePeaks : (result?.peaks ?? []);
  return (
    <StudioLayout controls={controls}>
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
        error={run.error}
        cancelled={run.cancelled}
        status={wait.paused ? t("studio.canWaitPaused") : stream ? t("studio.speech.streaming") : t("studio.working")}
      >
        {bars.length || result ? (
          <div className="space-y-3">
            <Waveform
              peaks={bars}
              progress={run.busy ? 1 : progress}
              label={t("studio.speech.wave")}
              onSeek={(f) => {
                if (audio.current && result?.duration) audio.current.currentTime = f * result.duration;
              }}
            />
            {result && !run.busy && (
              <div className="flex flex-wrap items-center gap-2">
                <audio
                  ref={audio}
                  src={result.url}
                  onTimeUpdate={(e) => setProgress(result.duration ? e.currentTarget.currentTime / result.duration : 0)}
                  onPlay={() => setPlaying(true)}
                  onPause={() => setPlaying(false)}
                  onEnded={() => setPlaying(false)}
                  data-testid="speech-audio"
                />
                <Button size="sm" onClick={toggle}>
                  {playing ? <Pause className="size-4" /> : <Play className="size-4" />}
                  {playing ? t("studio.pause") : t("studio.play")}
                </Button>
                <Button size="sm" variant="outline" onClick={() => saveBlob(`yunshu-speech.${result.blob.type.includes("mpeg") ? "mp3" : "wav"}`, result.blob)}>
                  <Download className="size-4" />
                  {t("studio.download")}
                </Button>
              </div>
            )}
          </div>
        ) : (
          !run.busy && <p className="m-auto text-sm text-muted-foreground">{t("studio.speech.empty")}</p>
        )}
      </ResultSlot>
      <MediaHistory
        kind="audio"
        entries={history.entries}
        urls={urls}
        onRemove={(id) => void history.remove(id)}
        onClear={() => void history.clear()}
        onDownload={(e) => e.blob && saveBlob(`yunshu-${e.id}.${e.blob.type.includes("mpeg") ? "mp3" : "wav"}`, e.blob)}
        meta={(e) => <span>{String(e.meta.voice ?? "")}</span>}
      />
      <VoiceCloneDialog open={clone} onClose={() => setClone(false)} connection={connection} onCreated={(id) => void loadVoices().then(() => setVoice(id))} />
    </StudioLayout>
  );
}
