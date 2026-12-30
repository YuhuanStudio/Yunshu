import { toast } from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";

/** A control whose back end does not exist yet says so when it is used; it never pretends to have worked. */
export const notYet = () =>
  void toast.info(t("work.notYet"), t("work.notYetHelp"), { id: "not-yet" });
