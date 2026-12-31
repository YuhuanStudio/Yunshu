import { useState } from "react";
import { Button, Card, IconButton, Textarea } from "@yuhuanowo/yunui";
import { AudioPlayer, VideoPlayer } from "@yuhuanowo/yunui/patterns";
import { AudioLines, Film, X } from "lucide-react";
import type { Connection } from "../api";
import { t } from "../i18n/index.ts";
import type { Engine } from "../ui";
import { modelLabel } from "../ui";
import type { Attached } from "./attached.ts";
import ContinueMenu from "./ContinueMenu";

/** What the chat model will be given, said before anything is sent. */
export interface Reach {
  /** It takes sound as it is. */
  hears: boolean;
  /** It takes pictures, so a video's frames reach it. */
  sees: boolean;
  /** It takes a video itself; `videoSound`: with its sound. */
  watches?: boolean;
  videoSound?: boolean;
}

const playerLabels = () => ({
  play: t("playground.media.play"),
  pause: t("playground.media.pause"),
  seek: t("playground.media.seek"),
  error: t("playground.media.playError"),
  retry: t("playground.error.retry"),
});

function reachLine(
  file: Attached,
  { hears, sees, watches, videoSound }: Reach,
) {
  if (file.kind === "audio") {
    if (file.transcript !== undefined && !file.noWords)
      return t("playground.media.sendsWords");
    return hears && file.url.startsWith("data:audio/wav")
      ? t("playground.media.sendsSound")
      : "";
  }
  if (watches)
    return videoSound
      ? t("playground.media.sendsVideo")
      : file.transcript?.trim()
        ? t("playground.media.sendsVideoWords")
        : t("playground.media.sendsVideoSilent");
  const n = sees ? (file.frames?.length ?? 0) : 0;
  const words = !!file.transcript?.trim();
  if (n)
    return t(
      words ? "playground.media.sendsBoth" : "playground.media.sendsFrames",
      { n, s: Math.round(file.seconds ?? 0) },
    );
  if (words) return t("playground.media.sendsWordsOnly");
  return t("playground.media.sendsNothing");
}

export default function MediaCard({
  file,
  reach,
  connection,
  engine,
  onChange,
  onRemove,
}: {
  file: Attached;
  reach?: Reach;
  connection: Connection;
  engine: Engine;
  /** Present while it waits to be sent: the words can be corrected. */
  onChange?: (patch: Partial<Attached>) => void;
  onRemove?: () => void;
}) {
  const [original, setOriginal] = useState(false);
  const pending = !!onChange;
  const working = file.state === "working";
  const Icon = file.kind === "video" ? Film : AudioLines;
  const words = original && file.spoken ? file.spoken : file.transcript;
  return (
    // the box that scrolls is ours; the card keeps its own look
    <div
      className={`w-full min-w-0 text-left ${pending ? "max-h-[46vh] overflow-y-auto" : ""}`}
      data-testid={`media-${file.kind}`}
    >
      <Card>
        <div className="space-y-2 p-3">
          <div className="flex min-w-0 items-center gap-2 text-sm">
            <Icon
              size={15}
              className="shrink-0 text-muted-foreground"
              aria-hidden
            />
            <span className="min-w-0 flex-1 truncate" title={file.name}>
              {file.name}
            </span>
            {onRemove && (
              <IconButton
                size="xs"
                icon={<X size={13} />}
                label={t("playground.media.remove", { name: file.name })}
                onClick={onRemove}
              />
            )}
          </div>
          {file.kind === "video" ? (
            <VideoPlayer
              src={file.url}
              downloadName={pending ? undefined : file.name}
              // narrower than this and its controls lie over one another
              className={pending ? "w-full max-w-xs" : "max-w-sm"}
              labels={{
                ...playerLabels(),
                download: t("studio.download"),
                player: file.name,
              }}
            />
          ) : (
            <AudioPlayer
              src={file.url}
              waveform
              downloadName={pending ? undefined : file.name}
              labels={{ ...playerLabels(), download: t("studio.download") }}
            />
          )}
          {file.kind === "video" && !!file.frames?.length && (
            <div
              className="flex gap-1 overflow-x-auto"
              data-testid="media-frames"
            >
              {file.frames.map((f, i) => (
                <img
                  key={i}
                  src={f}
                  alt={`${(file.times?.[i] ?? 0).toFixed(1)} s`}
                  title={`${(file.times?.[i] ?? 0).toFixed(1)} s`}
                  className="h-10 w-auto shrink-0 rounded"
                />
              ))}
            </div>
          )}
          {file.kind === "video" &&
            file.frames &&
            !file.frames.length &&
            !working && (
              <p className="text-xs text-warning">
                {t("playground.media.noFrames")}
              </p>
            )}
          {working && (
            <p className="text-xs text-muted-foreground" role="status">
              {t(
                file.kind === "video"
                  ? "playground.media.workingVideo"
                  : "playground.media.workingAudio",
              )}
            </p>
          )}
          {!working && file.transcript !== undefined && !file.noWords && (
            <div className="space-y-1">
              <p className="text-xs text-muted-foreground">
                {t(
                  pending
                    ? "playground.media.heardEdit"
                    : "playground.media.heard",
                  { model: modelLabel(file.transcriber ?? "") },
                )}
              </p>
              {pending && !original ? (
                <Textarea
                  autoGrow
                  rows={2}
                  maxRows={5}
                  value={file.transcript}
                  aria-label={t("playground.media.words")}
                  data-testid="media-words"
                  onChange={(e) => onChange({ transcript: e.target.value })}
                />
              ) : (
                <p
                  className="whitespace-pre-wrap text-sm"
                  data-testid="media-words"
                >
                  {words}
                </p>
              )}
              {file.spoken && (
                <Button
                  size="sm"
                  variant="ghost"
                  className="-ml-3"
                  aria-pressed={original}
                  onClick={() => setOriginal(!original)}
                >
                  {t(
                    original
                      ? "playground.zh.showConverted"
                      : "playground.zh.showOriginal",
                  )}
                </Button>
              )}
            </div>
          )}
          {!working && file.noWords && (
            <p className="text-xs text-warning" role="status">
              {file.noWords === "noModel"
                ? t("playground.media.noSpeechModel")
                : file.noWords === "empty"
                  ? t("playground.media.noWordsHeard")
                  : t("playground.media.writeFailed", {
                      why: file.noWords,
                    })}{" "}
              {file.noWords === "noModel" && (
                <a className="underline" href="#/models">
                  {t("playground.media.getModel")}
                </a>
              )}
            </p>
          )}
          {!working && !file.noWords && !!file.skipped?.length && (
            <p className="text-xs text-warning" data-testid="media-skipped">
              {file.skipped
                .map((s) =>
                  t("playground.media.skipped", {
                    model: modelLabel(s.model),
                    why: s.reason,
                    used: modelLabel(file.transcriber ?? ""),
                  }),
                )
                .join(" ")}
            </p>
          )}
          {!working && reach && (
            <p
              className="text-xs text-muted-foreground"
              data-testid="media-reach"
            >
              {reachLine(file, reach)}
            </p>
          )}
          {!pending && (
            <ContinueMenu
              connection={connection}
              engine={engine}
              here="chat"
              subject={{
                kind: file.kind as "audio" | "video",
                url: file.url,
                name: file.name,
                text: file.transcript,
              }}
            />
          )}
        </div>
      </Card>
    </div>
  );
}
