import type { EngineModelStatus } from "./api";
import { t } from "./i18n/index";

/** The engine reports that this idle model may have been moved to SSD. */
export function MemoryTakenNotice({ model }: { model: EngineModelStatus }) {
  if (!model.memory_taken?.by) return null;
  return (
    <p
      className="mt-1 break-words text-xs text-muted-foreground"
      data-testid="memory-taken"
    >
      {t("models.memoryTaken", { by: model.memory_taken.by })}
    </p>
  );
}
