import { rowLabels } from "./copy-labels.ts";
import { DetailList, DetailRow } from "@yuhuanowo/yunui/patterns";
import { Details } from "./Details";
import { t } from "./i18n/index.ts";

const REASONS = [
  "missing",
  "incomplete",
  "weights_only",
  "part",
  "drafter",
  "encoder",
  "alias",
] as const;

/** What the lists leave out and why, folded: nobody has to wonder where a folder went. */
export default function LeftOut({
  rows,
}: {
  rows?: { id: string; reason: string }[];
}) {
  if (!rows?.length) return null;
  return (
    <div data-testid="models-left-out">
      <Details label={t("parts.leftOut.title", { n: rows.length })}>
        <DetailList className="mt-2">
          {rows.map((row) => {
            const known = REASONS.find((r) => r === row.reason);
            return (
              <DetailRow
                key={row.id}
                label={<span className="font-mono">{row.id}</span>}
                value={
                  known
                    ? // i18n-keys: parts.leftOut.reason.
                      t(`parts.leftOut.reason.${known}`)
                    : row.reason
                }
                mono={false}
                maxLines={6}
                labels={rowLabels()}
              />
            );
          })}
        </DetailList>
      </Details>
    </div>
  );
}
