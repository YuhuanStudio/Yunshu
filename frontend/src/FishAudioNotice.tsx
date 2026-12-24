import type { EngineModelStatus } from "./api";
import { Details } from "./Details";

/** Attribution and the checkpoint's own notice when a Fish model is loaded. */
export function FishAudioNotice({ model }: { model: EngineModelStatus }) {
  if (!model.loaded || !model.fish_audio_notice) return null;
  return (
    // i18n-ignore: the licence fixes this attribution wording
    <Details label="Built with Fish Audio">
      <p className="mt-1 whitespace-pre-wrap break-words">
        {model.fish_audio_notice}
      </p>
    </Details>
  );
}
