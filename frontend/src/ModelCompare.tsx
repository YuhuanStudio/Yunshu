import {
  Button,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogTitle,
  EmptyValue,
  Field,
  IconButton,
  Switch,
  Table,
  TableHead,
  Tbody,
  Td,
  Thead,
  Tr,
} from "@yuhuanowo/yunui";
import { CapabilityBadge } from "@yuhuanowo/yunui/patterns";
import { X } from "lucide-react";
import { useState, type ReactNode } from "react";
import { ModelModalities } from "./ModelModalities";
import { useCapabilities } from "./model-capabilities";
import { ModelName } from "./ModelName";
import { ModelSize } from "./ModelSize";
import { ModelActivityCell } from "./ModelsActivity";
import { modelState, retention } from "./model-state";
import { identityOf } from "./model-directory";
import { t } from "./i18n/index.ts";
import { routeHref } from "./route";
import {
  modelLabel,
  number,
  supportsChat,
  useMinWidth,
  type Model,
} from "./ui";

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

function Capabilities({ id }: { id: string }) {
  const capabilities = useCapabilities(id);
  return capabilities.length ? (
    <span className="flex flex-wrap gap-1">
      {capabilities.map((c) => (
        <CapabilityBadge key={c} capability={c} />
      ))}
    </span>
  ) : (
    "—"
  );
}

interface Row {
  key: string;
  label: string;
  /** What the cell comes down to: models that say the same here do not differ. Without it the row is always shown. */
  same?: (m: Model) => string;
  cell: (m: Model) => ReactNode;
}

const rows = (): Row[] => {
  const of = (m: Model) => identityOf(m.id);
  const params = (m: Model) => m.parameters ?? of(m).parameters;
  const bits = (m: Model) => m.quantization?.bits ?? of(m).quantBits;
  const context = (m: Model) => m.context_length ?? of(m).contextLength;
  return [
    {
      key: "state",
      label: t("models.list.compare.row.state"),
      same: (m) => modelState(m).text,
      cell: (m) => modelState(m).text,
    },
    {
      key: "developer",
      label: t("models.detail.facts.developer"),
      same: (m) => of(m).developer ?? "",
      cell: (m) => of(m).developer ?? "—",
    },
    {
      key: "modalities",
      label: t("models.detail.facts.modalities"),
      same: (m) => [...of(m).inputs, ">", ...of(m).outputs].join(),
      cell: (m) => <ModelModalities identity={of(m)} />,
    },
    {
      key: "capabilities",
      label: t("models.detail.facts.capabilities"),
      cell: (m) => <Capabilities id={m.id} />,
    },
    {
      key: "params",
      label: t("models.detail.facts.parameters"),
      same: (m) => String(params(m) ?? ""),
      cell: (m) => {
        const n = params(m);
        return n ? paramsText(n) : empty("params");
      },
    },
    {
      key: "quant",
      label: t("models.detail.facts.quant"),
      same: (m) => String(bits(m) ?? ""),
      cell: (m) => {
        const n = bits(m);
        return n ? t("models.detail.facts.bits", { bits: n }) : empty("quant");
      },
    },
    {
      key: "context",
      label: t("models.detail.facts.context"),
      same: (m) => String(context(m) ?? ""),
      cell: (m) => {
        const n = context(m);
        return n ? contextText(n) : empty("context");
      },
    },
    {
      key: "disk",
      label: t("models.detail.facts.disk"),
      same: (m) => (m.size_gb ?? 0).toFixed(1),
      cell: (m) => (m.size_gb ? <ModelSize gb={m.size_gb} /> : empty("size")),
    },
    {
      key: "speed",
      label: t("models.list.col.activity"),
      cell: (m) => <ModelActivityCell model={m} />,
    },
    {
      key: "keep",
      label: t("models.detail.facts.keep"),
      same: retention,
      cell: retention,
    },
  ];
};

/** Two to four models side by side, in a window over the list: what differs stands out, what is the same is quiet. */
export function ModelCompare({
  models,
  onRemove,
  onClose,
}: {
  models: readonly Model[];
  onRemove: (id: string) => void;
  onClose: () => void;
}) {
  const [onlyDiffers, setOnlyDiffers] = useState(false);
  const phone = !useMinWidth(640);
  const all = rows().map((r) => ({
    ...r,
    differs: !r.same || new Set(models.map(r.same)).size > 1,
  }));
  const shown = onlyDiffers ? all.filter((r) => r.differs) : all;
  const chat = models.filter(supportsChat);
  return (
    <Dialog open onOpenChange={(o) => !o && onClose()}>
      <DialogContent
        className="max-w-5xl"
        closeLabel={t("models.list.compare.close")}
        data-testid="model-compare"
      >
        <DialogTitle>
          {t("models.list.compare.title", { count: models.length })}
        </DialogTitle>
        <DialogDescription>{t("models.list.compare.note")}</DialogDescription>
        <Table
          scrollLabel={t("models.list.compare.title", { count: models.length })}
          className={`table-fixed ${phone ? "[&_td]:px-1.5! [&_th]:px-1.5!" : ""}`}
          style={{
            minWidth: phone
              ? 60 + models.length * 116
              : 112 + models.length * 200,
          }}
        >
          <Thead>
            <Tr>
              <TableHead className={phone ? "w-15" : "w-28"}>
                <span className="sr-only">
                  {t("models.list.compare.property")}
                </span>
              </TableHead>
              {models.map((m) => (
                <TableHead
                  key={m.id}
                  className="align-top font-normal text-foreground"
                >
                  <div className="flex items-start gap-1 py-1">
                    <div className="min-w-0 flex-1">
                      {phone ? (
                        <a
                          href={routeHref("models", undefined, m.id)}
                          className="block break-words text-ui font-medium hover:underline"
                        >
                          {modelLabel(m.id)}
                        </a>
                      ) : (
                        <ModelName id={m.id} link />
                      )}
                    </div>
                    {models.length > 2 && (
                      <IconButton
                        size="sm"
                        label={t("models.list.compare.unpick")}
                        icon={<X />}
                        onClick={() => onRemove(m.id)}
                      />
                    )}
                  </div>
                </TableHead>
              ))}
            </Tr>
          </Thead>
          <Tbody>
            {shown.map((r) => (
              <Tr key={r.key} data-differs={r.differs}>
                <Td className="text-muted-foreground">{r.label}</Td>
                {models.map((m) => (
                  <Td
                    key={m.id}
                    className={`tabular-nums ${r.differs ? "" : "text-muted-foreground"}`}
                  >
                    {r.cell(m)}
                  </Td>
                ))}
              </Tr>
            ))}
          </Tbody>
        </Table>
        <DialogFooter className="items-center sm:justify-between">
          <Field
            layout="check"
            label={t("models.list.compare.onlyDiffers")}
            className="w-auto"
          >
            <Switch checked={onlyDiffers} onCheckedChange={setOnlyDiffers} />
          </Field>
          {chat.length >= 2 && (
            <Button size="sm" asChild>
              <a
                href={routeHref("playground", {
                  action: "compare",
                  models: chat.map((m) => m.id).join(","),
                })}
                data-testid="compare-in-playground"
              >
                {t("models.list.compare.inPlayground")}
              </a>
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
