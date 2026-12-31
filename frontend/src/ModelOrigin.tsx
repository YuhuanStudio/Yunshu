import { rowLabels } from "./copy-labels.ts";
import { useEffect, useState, type ReactNode } from "react";
import { Card } from "@yuhuanowo/yunui";
import { DetailList, DetailRow } from "@yuhuanowo/yunui/patterns";
import { requestJson, type Connection } from "./api";
import { dateOnly } from "./i18n/format.ts";
import { t } from "./i18n/index.ts";
import { Section } from "./ModelSections";
import {
  hubParameters,
  hubUrl,
  parseHubFacts,
  type HubFacts,
} from "./model-origin.ts";
import { number } from "./ui";

/** The engine may have to ask the Hub first; the page does not wait for it. */
export function useHubFacts(
  connection: Connection,
  id: string,
  online: boolean,
): HubFacts | null {
  const [state, setState] = useState<{ id: string; facts: HubFacts | null }>();
  useEffect(() => {
    if (!online) return;
    const controller = new AbortController();
    requestJson<unknown>(
      connection,
      `/yunshu/models/${encodeURIComponent(id)}/hub`,
      { signal: controller.signal, timeoutMs: 60_000 },
    ).then(
      (body) => {
        if (!controller.signal.aborted)
          setState({ id, facts: parseHubFacts(body) });
      },
      // an older engine, a key that may not ask, no answer: nothing to show
      () => {},
    );
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, id, online]);
  return state?.id === id ? state.facts : null;
}

const link = (url: string | null, text: string): ReactNode =>
  url ? (
    <a
      className="break-all underline underline-offset-4"
      href={url}
      target="_blank"
      rel="noopener noreferrer"
    >
      {text}
    </a>
  ) : (
    text
  );

const row = (label: string, value: ReactNode, mono = false) =>
  value ? (
    <DetailRow label={label} mono={mono} value={value} labels={rowLabels()} />
  ) : null;

const params = (n: number) =>
  n >= 1e9
    ? `${number(n / 1e9, n >= 1e10 ? 0 : 1)}B`
    : `${number(n / 1e6, 0)}M`;

/** Where this build comes from: the copy on this Mac, and the model it was made from. */
export function ModelOrigin({
  facts,
  widths,
  parameters,
  lookupTables,
}: {
  facts: HubFacts;
  /** Bit widths the weights are packed at, from the model card. */
  widths: number[];
  /** The model card's own parameter count, which the quick facts show. */
  parameters: number | null;
  lookupTables: boolean;
}) {
  const { repository, build, upstream, finetunedFrom } = facts;
  // the folder's repository is itself the original when no copy was made
  const original = build !== null || repository?.repo !== upstream.repo;
  const tool = build?.tool
    ? [build.tool.name, build.tool.version].filter(Boolean).join(" ")
    : null;
  const how = [
    build?.method,
    build?.kind === "quantized" && widths.length
      ? t("models.detail.facts.bits", {
          bits: [...widths].sort((a, b) => a - b).join(" / "),
        })
      : null,
  ]
    .filter(Boolean)
    .join(" · ");
  const copy = original && (repository || build);
  const total = hubParameters(upstream.parameters, parameters, lookupTables);
  return (
    <Section title={t("models.detail.origin.title")} data-testid="model-origin">
      <Card className="grid gap-4 p-5 sm:grid-cols-2">
        {copy && (
          <div data-testid="origin-build">
            <p className="mb-2 text-sm font-medium">
              {t("models.detail.origin.build")}
            </p>
            <DetailList ariaLabel={t("models.detail.origin.build")}>
              {repository &&
                row(
                  t("models.detail.origin.repository"),
                  link(repository.url, repository.repo),
                  true,
                )}
              {build?.by &&
                row(
                  t(
                    build.kind === "quantized"
                      ? "models.detail.origin.quantizedBy"
                      : "models.detail.origin.convertedBy",
                  ),
                  build.by,
                )}
              {row(t("models.detail.origin.tool"), tool)}
              {row(t("models.detail.origin.method"), how)}
              {build?.date != null &&
                row(t("models.detail.origin.date"), dateOnly(build.date))}
            </DetailList>
          </div>
        )}
        <div data-testid="origin-model">
          <p className="mb-2 text-sm font-medium">
            {t("models.detail.origin.original")}
          </p>
          <DetailList ariaLabel={t("models.detail.origin.original")}>
            {row(
              t("models.detail.origin.repository"),
              link(upstream.url, upstream.repo),
              true,
            )}
            {row(t("models.detail.origin.maker"), upstream.author)}
            {upstream.created != null &&
              row(
                t("models.detail.origin.published"),
                dateOnly(upstream.created),
              )}
            {upstream.license &&
              row(
                t("models.detail.facts.license"),
                link(upstream.licenseUrl, upstream.license),
              )}
            {row(
              t("models.detail.facts.languages"),
              upstream.languages.join(", "),
            )}
            {total &&
              row(
                t(
                  total.withTables
                    ? "models.detail.origin.parametersWithTables"
                    : "models.detail.facts.parameters",
                ),
                params(total.count),
                true,
              )}
            {finetunedFrom.length > 0 &&
              row(
                t("models.detail.origin.finetunedFrom"),
                <span className="space-x-2">
                  {finetunedFrom.map((r) => (
                    <span key={r}>{link(hubUrl(r), r)}</span>
                  ))}
                </span>,
                true,
              )}
          </DetailList>
        </div>
      </Card>
    </Section>
  );
}
