import { useState } from "react";
import { Button, Chip, StateMessage, StatusIndicator } from "@yuhuanowo/yunui";
import { CommandOutput } from "@yuhuanowo/yunui/ai";
import { Globe, Square, SquareTerminal } from "lucide-react";
import { t } from "../i18n/index.ts";
import type { BenchJob } from "./types.ts";

/** What background programs write, one at a time. */
export function OutputPane({ jobs }: { jobs: readonly BenchJob[] }) {
  const [chosen, setChosen] = useState("");
  const [follow, setFollow] = useState(true);
  const job = jobs.find((j) => j.id === chosen) ?? jobs[0];
  if (!job)
    return (
      <div className="flex min-h-0 flex-1 items-center justify-center p-4">
        <StateMessage
          size="panel"
          icon={<SquareTerminal />}
          title={t("work.bench.outputEmpty")}
          description={t("work.bench.outputHelp")}
        />
      </div>
    );
  const failed = !job.running && !!job.exitCode;
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2 px-3 pb-3">
      {jobs.length > 1 && (
        <div className="flex flex-wrap gap-1">
          {jobs.map((j) => (
            <Chip
              key={j.id}
              pressed={j.id === job.id}
              onClick={() => setChosen(j.id)}
            >
              <span className="max-w-32 truncate font-mono">{j.command}</span>
            </Chip>
          ))}
        </div>
      )}
      <div
        className="flex min-w-0 flex-wrap items-center gap-2"
        data-testid="job-header"
      >
        <StatusIndicator
          status={job.running ? "online" : failed ? "busy" : "neutral"}
          pulse={job.running}
        />
        <span
          className="min-w-0 flex-1 truncate font-mono text-xs"
          title={job.command}
        >
          {job.command}
        </span>
        {job.url && (
          <Button size="sm" variant="secondary" asChild>
            <a href={job.url} target="_blank" rel="noreferrer">
              <Globe aria-hidden size={14} />
              {t("bench.openPage")}
            </a>
          </Button>
        )}
        {job.running && job.onStop && (
          <Button size="sm" variant="secondary" onClick={job.onStop}>
            <Square aria-hidden size={12} />
            {t("bench.stop")}
          </Button>
        )}
      </div>
      <CommandOutput
        output={job.output}
        running={job.running}
        exitCode={job.exitCode}
        labels={{
          region: t("work.bench.output"),
          running: t("bench.status.running"),
          stopped: t("bench.status.stopped"),
          waiting: t("bench.status.pending"),
          empty: t("bench.output.empty"),
          exit: (code) => t("bench.output.exit", { code }),
          showHidden: (lines) => t("bench.output.show", { lines }),
          hideAgain: (lines) => t("bench.output.hide", { lines }),
          jump: t("bench.output.jump"),
          newLines: (lines) => t("bench.output.newLines", { lines }),
          copy: t("bench.copy"),
          copied: t("bench.copied"),
          copyFailed: t("bench.copyFailed"),
        }}
        follow={follow}
        onFollowChange={setFollow}
        className="flex min-h-0 flex-1 flex-col"
        heightClass="min-h-0 max-h-none flex-1"
      />
    </div>
  );
}
