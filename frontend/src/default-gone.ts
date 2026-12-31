/** What a feature says when its default model is not there any more: nothing is used in its place. */
import { toast } from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";
import { modelLabel } from "./ui";

export const goneText = (name: string) =>
  t("playground.default.gone", { model: name });

const said = new Set<string>();
/** Said once for each missing model while the window is open. */
export function sayGone(id: string) {
  if (said.has(id)) return;
  said.add(id);
  toast.warning(goneText(modelLabel(id)), undefined, {
    action: {
      label: t("playground.default.choose"),
      onClick: () => (location.hash = "#/settings/defaults"),
    },
  });
}
