import { ChatAttachment, ChatAttachmentList } from "@yuhuanowo/yunui/chat";
import { ContentImage } from "@yuhuanowo/yunui/content";
import { AudioPlayer, VideoPlayer } from "@yuhuanowo/yunui/patterns";
import { File, Link } from "lucide-react";
import { t } from "../i18n/index.ts";
import type { MediaItem } from "./view.ts";

const playerLabels = () => ({
  play: t("playground.media.play"),
  pause: t("playground.media.pause"),
  seek: t("playground.media.seek"),
  error: t("playground.media.playError"),
  retry: t("playground.error.retry"),
  download: t("studio.download"),
});

/** What an agent sent besides words, in YunUI's own parts. A web link is fetched only when it is opened. */
export default function Media({ items }: { items: readonly MediaItem[] }) {
  return (
    <div
      className="flex w-full max-w-sm flex-col gap-2"
      data-testid="agent-media"
    >
      {items.map((item, i) => {
        const url = item.data ? `data:${item.mime};base64,${item.data}` : "";
        const name = item.name || item.uri?.split("/").pop() || item.mime;
        if (url && item.kind === "image")
          return (
            <ContentImage
              key={i}
              src={url}
              alt={name}
              className="w-full rounded-xl"
            />
          );
        if (url && item.kind === "audio")
          return (
            <AudioPlayer
              key={i}
              src={url}
              title={name}
              labels={playerLabels()}
            />
          );
        if (url && item.kind === "video")
          return (
            <VideoPlayer
              key={i}
              src={url}
              title={name}
              labels={playerLabels()}
            />
          );
        const web = item.kind === "link" && /^https?:/.test(item.uri ?? "");
        return (
          <ChatAttachmentList key={i} label={t("agent.media.files")}>
            <ChatAttachment
              name={web ? item.uri : name}
              icon={web ? <Link size={16} /> : <File size={16} />}
              meta={
                item.note === "too_large"
                  ? t("agent.media.tooLarge")
                  : item.note === "outside"
                    ? t("agent.media.outside")
                    : item.note === "empty"
                      ? t("agent.media.empty")
                      : undefined
              }
              onOpen={
                web
                  ? () => window.open(item.uri, "_blank", "noopener,noreferrer")
                  : undefined
              }
              openLabel={web ? item.uri : undefined}
            />
          </ChatAttachmentList>
        );
      })}
    </div>
  );
}
