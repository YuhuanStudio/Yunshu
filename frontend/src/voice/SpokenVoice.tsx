/** The voice of spoken answers in the chat, beside the model picker. */
import type { Connection } from "../api";
import { t } from "../i18n/index.ts";
import { useVoices, VoicePicker } from "./VoicePicker";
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
    <VoicePicker
      variant="ghost"
      align="end"
      size="sm"
      className="max-w-40"
      connection={connection}
      model={model}
      voices={ownVoices(listed, names)}
      value={value}
      onChange={onChange}
      label={t("studio.live.voice")}
    />
  );
}
