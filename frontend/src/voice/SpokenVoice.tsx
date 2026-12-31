/** The voice of spoken answers in the chat, right behind the chip that turns them on. */
import type { Connection } from "../api";
import { t } from "../i18n/index.ts";
import { useVoices } from "./use-voices.ts";
import { VoiceButton } from "./VoiceField";
import { ownVoices } from "./voices.ts";

export default function SpokenVoice({
  connection,
  model,
  names,
  value,
  onChange,
}: {
  connection: Connection;
  model: string;
  /** The model card's names, shown until the engine's list answers. */
  names: readonly string[];
  value: string;
  onChange: (id: string) => void;
}) {
  const listed = useVoices(connection, model);
  return (
    <VoiceButton
      connection={connection}
      model={model}
      voices={ownVoices(listed, names)}
      value={value}
      onChange={onChange}
      label={t("studio.live.voice")}
    />
  );
}
