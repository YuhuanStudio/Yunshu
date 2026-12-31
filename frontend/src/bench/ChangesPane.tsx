import { StateMessage } from "@yuhuanowo/yunui";
import { FileDiff } from "lucide-react";
import { CodeBlock } from "../LazyCodeBlock.tsx";
import { t } from "../i18n/index.ts";
import type { BenchChange } from "./types.ts";

const KIND = { add: "add", del: "remove", ctx: "context" } as const;

/** One code block for each changed file: its lines, numbers and marks. */
export function ChangesPane({ changes }: { changes: readonly BenchChange[] }) {
  if (!changes.length)
    return (
      <div className="flex min-h-0 flex-1 items-center justify-center p-4">
        <StateMessage
          size="panel"
          icon={<FileDiff />}
          title={t("work.bench.changesEmpty")}
          description={t("work.bench.changesHelp")}
        />
      </div>
    );
  return (
    <div
      className="min-h-0 flex-1 space-y-4 overflow-y-auto px-3 pb-6"
      data-testid="diff-view"
    >
      {changes.map((change) => {
        const count = (type: string) =>
          change.lines.filter((l) => l.type === type).length;
        return (
          <section key={change.path}>
            <div className="flex items-center gap-2 pb-1 font-mono text-xs">
              <span className="min-w-0 flex-1 truncate">{change.path}</span>
              <span className="text-success">+{count("add")}</span>
              <span className="text-error">−{count("del")}</span>
            </div>
            <CodeBlock
              language="diff"
              filename={change.path.split("/").at(-1)}
              showLineNumbers
              lines={change.lines.map((l) => ({
                content: l.text,
                kind: KIND[l.type],
                oldNumber: l.old ?? null,
                number: l.new ?? null,
              }))}
            >
              {change.lines.map((l) => l.text).join("\n")}
            </CodeBlock>
          </section>
        );
      })}
    </div>
  );
}
