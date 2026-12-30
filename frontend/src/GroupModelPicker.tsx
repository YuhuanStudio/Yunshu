import { ModelSelect } from "@yuhuanowo/yunui/pickers";
import { t } from "./i18n/index.ts";
import { useModelDirectory } from "./model-directory";
import {
  countFooter,
  modelOptions,
  pickerFilters,
  pickerLabels,
  useModelPins,
} from "./ModelPicker";
import { supportsChat, type Model } from "./ui";

const LOADED = "__loaded";

/** Which model a member speaks with: whichever is loaded, or one of the engine's chat models. */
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
  const chat = models.filter((m) =>
    kind === "image" ? /image|diffusion/i.test(m.kind) : supportsChat(m),
  );
  const options = [
    { id: LOADED, label: t("groups.model.loaded"), group: "" },
    ...modelOptions(chat),
  ];
  // A model chosen earlier that the engine no longer lists keeps its name.
  if (value && !chat.some((m) => m.id === value))
    options.push({ id: value, label: value, group: "" });
  return (
    <ModelSelect
      className="w-full"
      aria-label={label}
      size={size}
      options={options}
      {...pins}
      value={value || LOADED}
      onChange={(id) => onChange(id === LOADED ? "" : id)}
      filters={pickerFilters(chat)}
      renderFooter={countFooter}
      labels={pickerLabels()}
    />
  );
}
