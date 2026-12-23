import { useCallback, useEffect, useRef, useState } from "react";
import { getRepoFit, type RepoFit } from "./admin-models-api";
import type { Connection } from "./api";
import { bytesText } from "./byte-format";
import { t } from "./i18n/index.ts";

const DOT = {
  fits: "bg-(--success)",
  tight: "bg-(--warning)",
  wont_fit: "bg-(--error)",
};

/** The fit of what the form names, asked a moment after typing stops. `check` answers for a submit that
 *  comes before that. A repository that cannot be read gives no answer: the download says why itself. */
export function useRepoFit(
  connection: Connection,
  repo: string | null,
  revision: string,
  patterns: string[],
) {
  const key = repo ? JSON.stringify([repo, revision, patterns]) : "";
  const asked = useRef<{ key: string; fit: Promise<RepoFit | null> } | null>(
    null,
  );
  const [answer, setAnswer] = useState<{ key: string; fit: RepoFit | null }>();
  const check = useCallback((): Promise<RepoFit | null> => {
    if (!key) return Promise.resolve(null);
    if (asked.current?.key !== key) {
      const [r, rev, p] = JSON.parse(key) as [string, string, string[]];
      const fit = getRepoFit(connection, r, rev, p).catch(() => null);
      asked.current = { key, fit };
      void fit.then((found) => setAnswer({ key, fit: found }));
    }
    return asked.current.fit;
  }, [connection, key]);
  useEffect(() => {
    asked.current = null;
  }, [connection]);
  useEffect(() => {
    if (!key) return;
    const id = setTimeout(() => void check(), 600);
    return () => clearTimeout(id);
  }, [key, check]);
  return { fit: answer?.key === key ? answer.fit : null, check };
}

/** Size, disk and memory in two lines, before anything is downloaded. */
export function FitLines({ fit }: { fit: RepoFit }) {
  const memory = fit.memory;
  return (
    <div className="space-y-1 text-sm" data-testid="download-fit" role="status">
      <p className={fit.diskOk ? "text-muted-foreground" : "text-error"}>
        {t(fit.diskOk ? "downloads.fit.size" : "downloads.fit.noDisk", {
          size: bytesText(fit.downloadBytes),
          free: bytesText(fit.diskFreeBytes),
          needed: bytesText(fit.diskNeededBytes),
        })}
      </p>
      {memory && (
        <>
          <p className="flex items-center gap-2" data-verdict={memory.verdict}>
            {/* decorative: the words beside it say the verdict */}
            <span
              aria-hidden
              className={`size-2 shrink-0 rounded-full ${DOT[memory.verdict]}`}
            />
            <span>
              {t(`downloads.fit.${memory.verdict}`)}
              <span className="text-muted-foreground">
                {" · "}
                {t("downloads.fit.weights", {
                  weights: bytesText(memory.weightsBytes),
                  memory: bytesText(memory.memoryBytes),
                })}
              </span>
            </span>
          </p>
          {memory.verdict === "wont_fit" && (
            <p className="break-words text-xs text-muted-foreground">
              {[memory.reason, ...memory.notes].join(" ")}
            </p>
          )}
        </>
      )}
    </div>
  );
}
