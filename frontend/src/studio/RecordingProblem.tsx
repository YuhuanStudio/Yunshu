import { Button } from "@yuhuanowo/yunui";
import { openSecure, useHttpsPort } from "../move-origin.ts";
import { t } from "../i18n/index.ts";

/** Why a recording did not start; over plain HTTP, the way to the same console in HTTPS. */
export function RecordingProblem({ error }: { error: string | null }) {
  const insecure = error === "insecure";
  const port = useHttpsPort(insecure);
  if (!error) return null;
  return (
    <div className="flex flex-wrap items-center gap-2">
      <p className="m-0 text-xs text-error">
        {t(insecure ? "studio.rec.insecure" : "studio.rec.denied")}
      </p>
      {insecure && port != null && (
        <Button
          size="sm"
          onClick={() => openSecure(port)}
          data-testid="recording-https"
        >
          {t("studio.live.secure.open")}
        </Button>
      )}
    </div>
  );
}
