import { IconButton, Skeleton, StateMessage, toast } from "@yuhuanowo/yunui";
import { ContentImage } from "@yuhuanowo/yunui/content";
import { Copy, Download, Images } from "lucide-react";
import { t } from "../i18n/index.ts";
import { saveBlob } from "../save-blob.ts";
import type { GeneratedImage } from "./generated-image.ts";
import { imageBlob } from "./keep-image.ts";

/** A drawn picture in the reply: YunUI's content picture, which opens in its own lightbox. */
export default function GeneratedPicture({
  image,
  stopped,
}: {
  image: GeneratedImage;
  /** The reply ended while the call was still running. */
  stopped: boolean;
}) {
  const failed = image.status === "failed" || (stopped && !image.url);
  const copy = async () => {
    try {
      await navigator.clipboard.write([
        new ClipboardItem({ "image/png": imageBlob(image.url!) }),
      ]);
      toast.success(t("playground.image.copied"));
    } catch {
      toast.error(t("playground.image.copyFailed"));
    }
  };
  return (
    <div
      className="flex w-full max-w-sm flex-col items-start gap-1"
      data-testid="generated-image"
    >
      {image.url ? (
        <>
          <ContentImage
            src={image.url}
            alt={image.prompt ?? ""}
            className="w-full rounded-xl"
          />
          <div className="flex items-center gap-1">
            <IconButton
              size="sm"
              label={t("studio.download")}
              icon={<Download size={14} />}
              onClick={() =>
                saveBlob(`yunshu-${image.id}.png`, imageBlob(image.url!))
              }
            />
            {typeof ClipboardItem !== "undefined" && (
              <IconButton
                size="sm"
                label={t("playground.image.copy")}
                icon={<Copy size={14} />}
                onClick={() => void copy()}
              />
            )}
            <IconButton
              size="sm"
              label={t("playground.image.openStudio")}
              icon={<Images size={14} />}
              onClick={() => {
                location.hash = `#/studio/image?work=${encodeURIComponent(image.id)}`;
              }}
            />
            {image.size && (
              <span className="text-xs text-muted-foreground tabular-nums">
                {image.size.replace("x", " × ")}
              </span>
            )}
          </div>
        </>
      ) : failed ? (
        <StateMessage
          status="error"
          size="line"
          title={t("playground.image.failed")}
        />
      ) : (
        <Skeleton
          className="aspect-square w-full rounded-xl"
          aria-label={t("playground.image.drawing")}
          role="status"
        />
      )}
    </div>
  );
}
