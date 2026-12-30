import { copyLabels } from "../copy-labels.ts";
import { useEffect, useRef, useState } from "react";
import {
  Button,
  FileDropzone,
  Input,
  ListItem,
  SegmentedTray,
  Switch,
  CopyButton,
  Field,
} from "@yuhuanowo/yunui";
import {
  AudioPlayer,
  MediaEmptyState,
  type AudioPlayerHandle,
} from "@yuhuanowo/yunui/patterns";
import { Captions, Download, Mic, Square } from "lucide-react";
import type { Connection } from "../api";
import { t } from "../i18n/index.ts";
import { saveBlob } from "../save-blob";
import type { Engine } from "../ui";
import {
  KINDS,
  ResultSlot,
  StudioLayout,
  MediaHistory,
  StudioModelField,
  dropLabels,
  ensureLoaded,
  useChosenModel,
  useRun,
  useStudioHistory,
  useStudioModels,
} from "./studio-parts";
import { useRecorder } from "./studio-audio";
import {
  clock,
  parseTranscript,
  segmentAt,
  toSrt,
  toVtt,
  type Segment,
} from "./studio-lib";
import { postJson } from "./studio-net";

interface Shown {
  id: string | null;
  text: string;
  language: string | null;
  segments: Segment[];
  words: Segment[];
  duration: number | null;
  blob: Blob | null;
}

export function TranscribeSection({
  connection,
  engine,
  visible = true,
}: {
  connection: Connection;
  engine: Engine;
  visible?: boolean;
}) {
  const models = useStudioModels(engine, KINDS.transcribe);
  const [model, setModel] = useChosenModel(models);
  const [task, setTask] = useState<"transcriptions" | "translations">(
    "transcriptions",
  );
  const [language, setLanguage] = useState("");
  const [wordStamps, setWordStamps] = useState(false);
  const [input, setInput] = useState<{ blob: Blob; name: string } | null>(null);
  const [shown, setShown] = useState<Shown | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  const [time, setTime] = useState(0);
  const player = useRef<AudioPlayerHandle | null>(null);
  const box = useRef<HTMLDivElement | null>(null);
  const rec = useRecorder();
  // recording with the section out of sight would be a microphone nobody knows is on: keep the clip, stop
  useEffect(() => {
    if (!visible && rec.recording)
      void rec
        .stop()
        .then((b) => b && setInput({ blob: b, name: "recording.webm" }));
  }, [visible, rec.recording]);
  const run = useRun();
  const history = useStudioHistory("transcribe");

  const playBlob = shown?.blob ?? input?.blob ?? null;
  useEffect(() => {
    if (!playBlob) return setUrl(null);
    const u = URL.createObjectURL(playBlob);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [playBlob]);

  const go = () =>
    run.start(async (signal) => {
      if (!input) return;
      await ensureLoaded(connection, models, model, signal);
      const form = new FormData();
      form.append("file", input.blob, input.name);
      form.append("model", model);
      form.append("response_format", "verbose_json");
      if (language.trim() && task === "transcriptions")
        form.append("language", language.trim());
      if (wordStamps) {
        form.append("timestamp_granularities", "word");
        form.append("timestamp_granularities", "segment");
      }
      const p = parseTranscript(
        await postJson<unknown>(connection, `/audio/${task}`, { form }, signal),
      );
      const entry = await history.add({
        title: p.text.slice(0, 80) || input.name,
        model,
        meta: {
          text: p.text,
          language: p.language,
          segments: p.segments,
          words: p.words,
          duration: p.duration,
          task,
        },
        blob: input.blob,
      });
      setShown({
        id: entry.id,
        text: p.text,
        language: p.language,
        segments: p.segments,
        words: p.words,
        duration: p.duration,
        blob: input.blob,
      });
    }, t("studio.transcribe.failed"));

  const active = shown ? segmentAt(shown.segments, time) : -1;
  const seek = (s: number) => {
    player.current?.seek(s);
    void box.current?.querySelector("audio")?.play();
  };
  const exportAs = (kind: "txt" | "srt" | "vtt") => {
    if (!shown) return;
    const body =
      kind === "srt"
        ? toSrt(shown.segments)
        : kind === "vtt"
          ? toVtt(shown.segments)
          : shown.text;
    saveBlob(
      `yunshu-transcript.${kind}`,
      new Blob([body], { type: "text/plain;charset=utf-8" }),
    );
  };

  const controls = (
    <>
      <SegmentedTray
        aria-label={t("studio.transcribe.task")}
        value={task}
        onChange={setTask}
        options={[
          { value: "transcriptions", label: t("studio.transcribe.transcribe") },
          { value: "translations", label: t("studio.transcribe.translate") },
        ]}
      />
      <StudioModelField
        models={models}
        value={model}
        onChange={setModel}
        label={t("studio.model")}
      />
      <Field label={t("studio.transcribe.audio")}>
        <div className="space-y-2">
          <FileDropzone
            accept="audio/*,video/*"
            paste={visible}
            label={t("studio.rec.upload")}
            hint={t("studio.transcribe.noAudio")}
            labels={dropLabels()}
            items={
              input
                ? [
                    {
                      id: "input",
                      name: input.name,
                      size: input.blob.size,
                      status: "done",
                    },
                  ]
                : []
            }
            onRemove={() => setInput(null)}
            onFiles={(f) =>
              f[0] &&
              (setShown(null), setInput({ blob: f[0], name: f[0].name }))
            }
          />
          {rec.recording ? (
            <Button
              size="sm"
              variant="outline"
              onClick={() =>
                void rec
                  .stop()
                  .then(
                    (b) => b && setInput({ blob: b, name: "recording.webm" }),
                  )
              }
            >
              <Square className="size-4" />
              {t("studio.rec.stop", { s: rec.seconds })}
            </Button>
          ) : (
            <Button
              size="sm"
              variant="outline"
              onClick={() => void rec.start()}
            >
              <Mic className="size-4" />
              {t("studio.rec.start")}
            </Button>
          )}
          {rec.error && (
            <p className="text-xs text-error">
              {t(
                rec.error === "insecure"
                  ? "studio.rec.insecure"
                  : "studio.rec.denied",
              )}
            </p>
          )}
        </div>
      </Field>
      {task === "transcriptions" && (
        <Field
          label={t("studio.transcribe.language")}
          hint={t("studio.transcribe.languageHint")}
        >
          <Input
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            placeholder={t("studio.transcribe.auto")}
          />
        </Field>
      )}
      <Field
        layout="row"
        label={t("studio.transcribe.words")}
        hint={t("studio.transcribe.wordsHint")}
      >
        <Switch checked={wordStamps} onCheckedChange={setWordStamps} />
      </Field>
      <Button
        className="w-full"
        disabled={!model || !input || run.busy}
        onClick={() => void go()}
        data-testid="transcribe-go"
      >
        {task === "translations"
          ? t("studio.transcribe.runTranslate")
          : t("studio.transcribe.run")}
      </Button>
    </>
  );

  return (
    <StudioLayout controls={controls}>
      <ResultSlot
        testId="transcribe-result"
        minH="min-h-80"
        busy={run.busy}
        filled={!!shown}
        onCancel={run.cancel}
        onRetry={() => void go()}
        error={run.error}
        cancelled={run.cancelled}
        status={
          models.find((m) => m.id === model)?.loaded === false
            ? t("studio.loadingModel")
            : t("studio.transcribe.working")
        }
      >
        {url && (
          <div className="mb-3" ref={box} data-testid="transcribe-audio">
            <AudioPlayer
              ref={player}
              src={url}
              onTimeUpdate={setTime}
              waveform
              labels={{
                play: t("studio.play"),
                pause: t("studio.pause"),
                seek: t("studio.seek"),
                error: t("studio.failed"),
              }}
            />
          </div>
        )}
        {shown ? (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
              {shown.language && <span>{shown.language}</span>}
              {shown.duration != null && <span>{clock(shown.duration)}</span>}
              <CopyButton
                value={shown.text}
                labels={copyLabels(t("studio.copy"))}
              />
              <Button
                size="sm"
                variant="outline"
                onClick={() => exportAs("txt")}
              >
                <Download className="size-4" />
                TXT
              </Button>
              <Button
                size="sm"
                variant="outline"
                disabled={!shown.segments.length}
                onClick={() => exportAs("srt")}
              >
                SRT
              </Button>
              <Button
                size="sm"
                variant="outline"
                disabled={!shown.segments.length}
                onClick={() => exportAs("vtt")}
              >
                VTT
              </Button>
            </div>
            {shown.segments.length ? (
              <ol className="space-y-1" data-testid="transcribe-segments">
                {shown.segments.map((s, i) => (
                  <li key={i}>
                    <ListItem
                      className="items-start gap-3"
                      selected={i === active}
                      onClick={() => seek(s.start)}
                    >
                      <span className="shrink-0 font-mono text-xs tabular-nums text-muted-foreground">
                        {clock(s.start)}
                      </span>
                      <span className="whitespace-pre-wrap text-sm font-normal">
                        {shown.words.length
                          ? shown.words
                              .filter(
                                (w) =>
                                  w.start >= s.start - 0.01 && w.start < s.end,
                              )
                              .map((w, j) => (
                                <span
                                  key={j}
                                  className={
                                    time >= w.start && time < w.end
                                      ? "underline"
                                      : ""
                                  }
                                >
                                  {w.text}{" "}
                                </span>
                              ))
                          : s.text}
                      </span>
                    </ListItem>
                  </li>
                ))}
              </ol>
            ) : (
              <p
                className="whitespace-pre-wrap text-sm"
                data-testid="transcribe-text"
              >
                {shown.text}
              </p>
            )}
          </div>
        ) : (
          !run.busy &&
          !run.error &&
          !run.cancelled && (
            <MediaEmptyState
              icon={Captions}
              title={t("studio.transcribe.emptyTitle")}
              description={t("studio.transcribe.empty")}
            />
          )
        )}
      </ResultSlot>
      <MediaHistory
        entries={history.entries}
        onOpen={(e) => {
          const m = e.meta as {
            text?: string;
            language?: string | null;
            segments?: Segment[];
            words?: Segment[];
            duration?: number | null;
          };
          setShown({
            id: e.id,
            text: m.text ?? "",
            language: m.language ?? null,
            segments: m.segments ?? [],
            words: m.words ?? [],
            duration: m.duration ?? null,
            blob: e.blob ?? null,
          });
        }}
        onRemove={(id) => void history.remove(id)}
        onClear={() => void history.clear()}
        onDownload={(e) =>
          saveBlob(
            `yunshu-${e.id}.txt`,
            new Blob([String(e.meta.text ?? "")], {
              type: "text/plain;charset=utf-8",
            }),
          )
        }
        meta={(e) =>
          typeof e.meta.language === "string" ? e.meta.language : ""
        }
      />
    </StudioLayout>
  );
}
