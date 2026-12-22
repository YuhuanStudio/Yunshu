import type { EngineModelStatus } from "./api";

/** Attribution and the checkpoint's own notice when a Fish model is loaded. */
export function FishAudioNotice({ model }: { model: EngineModelStatus }) {
  if (!model.loaded || !model.fish_audio_notice) return null;
  return (
    <details
      className="mt-1 text-xs text-muted-foreground"
      onClick={(event) => event.stopPropagation()}
      onKeyDown={(event) => event.stopPropagation()}
    >
      {/* i18n-ignore: the licence fixes this attribution wording */}
      <summary className="cursor-pointer">Built with Fish Audio</summary>
      <p className="mt-1 whitespace-pre-wrap break-words">
        {model.fish_audio_notice}
      </p>
    </details>
  );
}
