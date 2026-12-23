import { useState } from "react";
import { Button, toast } from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";
import {
  readDefault,
  writeDefault,
  type ModelDefault,
} from "./playground-defaults.ts";

/** Keep the current parameters as this model's own, or forget them. */
export default function PlaygroundModelDefault({
  baseUrl,
  model,
  current,
}: {
  baseUrl: string;
  model: string;
  current: ModelDefault;
}) {
  const [, setVersion] = useState(0);
  const saved = !!readDefault(baseUrl, model);
  const write = (value: ModelDefault | null) => {
    if (!writeDefault(baseUrl, model, value))
      toast.error(t("playground.params.defaultFailed"));
    else if (value) toast.success(t("playground.params.defaultSaved"));
    setVersion((v) => v + 1);
  };
  return (
    <div className="flex flex-wrap gap-2" data-testid="model-default">
      <Button size="sm" variant="secondary" onClick={() => write(current)}>
        {t("playground.params.keepDefault")}
      </Button>
      {saved && (
        <Button size="sm" variant="ghost" onClick={() => write(null)}>
          {t("playground.params.forgetDefault")}
        </Button>
      )}
    </div>
  );
}
