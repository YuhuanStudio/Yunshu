import type { EngineModelStatus } from "./api";
import { t } from "./i18n/index";

/** The engine reports that this idle model may have been moved to SSD. */
/** `by` is the engine's own English: "a request", "loading <model>", or a name of its caller. */
function sentence(by: string) {
  if (by === "a request") return t("models.memoryTakenRequest");
  const loading = /^loading (.+)$/.exec(by);
  return loading
    ? t("models.memoryTakenLoading", { model: loading[1] })
    : t("models.memoryTaken");
}

export function MemoryTakenNotice({ model }: { model: EngineModelStatus }) {
  if (!model.memory_taken?.by) return null;
  return (
    <p
      className="mt-1 break-words text-xs text-muted-foreground"
      data-testid="memory-taken"
    >
      {sentence(model.memory_taken.by)}
    </p>
  );
}
