import { Picker, type PickerSingleProps } from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";

/** A group setting's menu: YunUI's Picker with this console's words. */
export function GroupChoice({ labels, ...props }: PickerSingleProps) {
  return (
    <Picker
      className="w-full"
      labels={{
        search: t("models.picker.search"),
        clearSearch: t("models.picker.clearSearch"),
        noResults: t("models.picker.noResults"),
        ...labels,
      }}
      {...props}
    />
  );
}
