import { EmptyState } from "@yuhuanowo/yunui";
import { LockKeyhole } from "lucide-react";
import { AdminKeyButton } from "./AdminKeyButton.tsx";
import { t } from "./i18n/index.ts";

/** The one place where the engine's pages ask for the admin key. */
export default function EngineGate({ baseUrl }: { baseUrl: string }) {
  return (
    <div data-testid="engine-gate">
      <EmptyState
        icon={<LockKeyhole />}
        title={t("shell.engine.gate.title")}
        description={t("shell.engine.gate.body")}
        action={<AdminKeyButton baseUrl={baseUrl} />}
      />
    </div>
  );
}
