import {
  Button,
  Card,
  EmptyValue,
  IconButton,
  Table,
  TableHead,
} from "@yuhuanowo/yunui";
import { X } from "lucide-react";
import type { ReactNode } from "react";
import { ModelModalities } from "./ModelModalities";
import { ModelName } from "./ModelName";
import { ModelSize } from "./ModelSize";
import { modelState, retention } from "./model-state";
import { COMPARE_MAX } from "./model-library";
import { identityOf } from "./model-directory";
import { t } from "./i18n/index.ts";
import { routeHref } from "./route";
import { number, type Model } from "./ui";

const paramsText = (n: number): string =>
  n >= 1e9
    ? `${number(n / 1e9, n >= 1e10 ? 0 : 1)}B`
    : `${number(n / 1e6, 0)}M`;

const contextText = (n: number): string =>
  n >= 1024 ? `${number(n / 1024, n % 1024 === 0 ? 0 : 1)}K` : String(n);

// i18n-keys: models.list.compare.empty.
const empty = (key: "size" | "params" | "quant" | "context") => (
  <EmptyValue
    label={t("models.detail.live.notMeasured")}
    why={t(`models.list.compare.empty.${key}`)}
    className="text-xs"
  />
);

/** Models side by side: what each is, what it needs and what it is doing, one column per model. */
export function ModelCompare({
  models,
  onRemove,
  onClear,
}: {
  models: readonly Model[];
  onRemove: (id: string) => void;
  onClear: () => void;
}) {
  if (models.length === 0) return null;
  const rows: { key: string; label: string; cell: (m: Model) => ReactNode }[] =
    [
      {
        key: "state",
        label: t("models.list.compare.row.state"),
        cell: (m) => modelState(m).text,
      },
      {
        key: "modalities",
        label: t("models.detail.facts.modalities"),
        cell: (m) => <ModelModalities identity={identityOf(m.id)} />,
      },
      {
        key: "params",
        label: t("models.detail.facts.parameters"),
        cell: (m) =>
          m.parameters ? paramsText(m.parameters) : empty("params"),
      },
      {
        key: "quant",
        label: t("models.detail.facts.quant"),
        cell: (m) =>
          m.quantization?.bits
            ? t("models.local.quant", { bits: m.quantization.bits })
            : empty("quant"),
      },
      {
        key: "context",
        label: t("models.detail.facts.context"),
        cell: (m) =>
          m.context_length ? contextText(m.context_length) : empty("context"),
      },
      {
        key: "disk",
        label: t("models.detail.facts.disk"),
        cell: (m) => (m.size_gb ? <ModelSize gb={m.size_gb} /> : empty("size")),
      },
      {
        key: "keep",
        label: t("models.detail.facts.keep"),
        cell: (m) => retention(m),
      },
    ];
  return (
    <Card className="space-y-3 p-4" data-testid="model-compare">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-sm font-semibold">
          {t("models.list.compare.title", { count: models.length })}
        </h2>
        {models.length < 2 && (
          <p className="text-xs text-muted-foreground">
            {t("models.list.compare.hint", { max: COMPARE_MAX })}
          </p>
        )}
        {models.length >= 2 && (
          <Button size="sm" variant="outline" className="ml-auto" asChild>
            <a
              href={routeHref("playground", {
                action: "compare",
                models: models.map((m) => m.id).join(","),
              })}
              data-testid="compare-in-playground"
            >
              {t("models.list.compare.inPlayground")}
            </a>
          </Button>
        )}
        <Button
          size="sm"
          variant="ghost"
          className={models.length >= 2 ? "" : "ml-auto"}
          onClick={onClear}
        >
          <X size={13} />
          {t("models.list.compare.clear")}
        </Button>
      </div>
      <div className="overflow-x-auto">
        <Table className="min-w-[520px] table-fixed">
          <thead>
            <tr>
              <TableHead uppercase={false} className="w-28" />
              {models.map((m) => (
                <TableHead
                  key={m.id}
                  uppercase={false}
                  className="align-top"
                >
                  <div className="flex items-start gap-1">
                    <div className="min-w-0 flex-1">
                      <ModelName id={m.id} link />
                    </div>
                    <IconButton
                      type="button"
                      label={t("models.list.compare.unpick")}
                      icon={<X size={13} />}
                      onClick={() => onRemove(m.id)}
                    />
                  </div>
                </TableHead>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key} className="border-t border-border">
                <th className="py-2 pr-3 text-left text-xs font-normal text-muted-foreground">
                  {r.label}
                </th>
                {models.map((m) => (
                  <td key={m.id} className="py-2 pr-3 tabular-nums">
                    {r.cell(m)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </Table>
      </div>
    </Card>
  );
}
