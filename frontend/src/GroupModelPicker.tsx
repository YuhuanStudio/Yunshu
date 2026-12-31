import { ModelSelect } from "@yuhuanowo/yunui/pickers";
import { createContext, useContext } from "react";
import { goneText } from "./default-gone.ts";
import { t } from "./i18n/index.ts";
import { useModelDirectory } from "./model-directory";
import {
  countFooter,
  modelOptions,
  pickerFilters,
  pickerLabels,
  useModelPins,
} from "./ModelPicker";
import { modelLabel, supportsChat, type Model } from "./ui";

/** The model a member of each kind has until another is chosen: the task's default. */
export const MemberDefault = createContext<(kind?: "chat" | "image") => string>(
  () => "",
);

/** Which model a member speaks with: always one named model. */
export function GroupModelPicker({
  models,
  value,
  onChange,
  label,
  size,
  kind = "chat",
}: {
  kind?: "chat" | "image";
  models: readonly Model[];
  value: string;
  onChange: (id: string) => void;
  label: string;
  size?: "sm" | "md";
}) {
  useModelDirectory();
  const pins = useModelPins();
  const fallback = useContext(MemberDefault);
  const chat = models.filter((m) =>
    kind === "image" ? /image|diffusion/i.test(m.kind) : supportsChat(m),
  );
  const options = modelOptions(chat);
  // A model chosen earlier that the engine no longer lists keeps its name.
  const gone = !!value && !chat.some((m) => m.id === value);
  if (gone) options.push({ id: value, label: value, group: "" });
  return (
    <>
      <ModelSelect
        className="w-full"
        aria-label={label}
        size={size}
        options={options}
        {...pins}
        value={value || fallback(kind)}
        onChange={onChange}
        filters={pickerFilters(chat)}
        renderFooter={countFooter}
        labels={pickerLabels()}
      />
      {gone && models.length > 0 && (
        <p className="m-0 mt-1 text-xs text-warning">
          {goneText(modelLabel(value))}
        </p>
      )}
    </>
  );
}
