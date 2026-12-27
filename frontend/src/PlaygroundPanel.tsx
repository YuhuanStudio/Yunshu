import {
  Suspense,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
} from "react";
import {
  CustomSelect,
  Field,
  Input,
  ListItem,
  SegmentedTray,
  Slider,
  Switch,
  Textarea,
} from "@yuhuanowo/yunui";
import { SettingsGroup } from "@yuhuanowo/yunui/patterns";
import { t } from "./i18n/index.ts";
import { fixed } from "./i18n/format.ts";
import PlaygroundSampling from "./PlaygroundSampling";
import PlaygroundModelDefault from "./PlaygroundModelDefault";
import { lazyPart } from "./lazy-page";
import { DIALECT_LABEL } from "./playground-ui-state";
import type { Dialect } from "./stream";
import type { Sampling } from "./playground-sampling.ts";
import type { ColumnProps } from "./PlaygroundCompare";
import type { ToolAction } from "./Playground";

const CompareSide = lazyPart(() =>
  import("./PlaygroundCompare").then((m) => ({ default: m.CompareSide })),
);
const CompareSampling = lazyPart(() =>
  import("./PlaygroundCompare").then((m) => ({ default: m.CompareSampling })),
);

const dialectOptions = (["chat", "responses", "messages"] as Dialect[]).map(
  (value) => ({ value, label: DIALECT_LABEL[value] }),
);

type Setter<T> = Dispatch<SetStateAction<T>>;
type Props = {
  compare: boolean;
  wide: boolean;
  columnProps: ColumnProps;
  specNote: ReactNode;
  loading: boolean;
  dialect: Dialect;
  setDialect: Setter<Dialect>;
  tools: readonly (ToolAction & { key: string })[];
  system: string;
  setSystem: Setter<string>;
  temperature: number;
  setTemperature: Setter<number>;
  maxTokens: number | null;
  setMaxTokens: Setter<number | null>;
  sampling: Sampling;
  setSampling: Setter<Sampling>;
  thinking: string;
  jsonMode: string;
  setJsonMode: Setter<string>;
  logprobs: boolean;
  setLogprobs: Setter<boolean>;
  model: string;
  baseUrl: string;
};

/** The Playground's parameters: the side column on a wide screen, a sheet elsewhere. */
export default function PlaygroundPanel(props: Props) {
  const {
    compare,
    wide,
    columnProps,
    specNote,
    loading,
    dialect,
    setDialect,
    tools,
    system,
    setSystem,
    temperature,
    setTemperature,
    maxTokens,
    setMaxTokens,
    sampling,
    setSampling,
    thinking,
    jsonMode,
    setJsonMode,
    logprobs,
    setLogprobs,
    model,
    baseUrl,
  } = props;
  const section = (title: string, body: ReactNode) => (
    <SettingsGroup title={title}>
      <div className="py-3">{body}</div>
    </SettingsGroup>
  );
  return (
    <div className="flex flex-col gap-4 p-3">
      {section(
        compare ? t("playground.panel.model") : t("playground.panel.format"),

        <div className="space-y-2">
          {wide && compare && (
            <Suspense fallback={<div aria-hidden="true" className="h-20" />}>
              <CompareSide {...columnProps} />
            </Suspense>
          )}
          <div role="group" aria-label={t("playground.header.apiFormat")}>
            <CustomSelect
              className="w-full"
              value={dialect}
              disabled={loading}
              onChange={(v) => setDialect(v as Dialect)}
              options={dialectOptions}
            />
          </div>
        </div>,
      )}
      {section(
        t("playground.panel.tools"),
        <div className="space-y-2.5">
          {/* YunUI's list rows, their own padding taken back: icons stand on the card's inner edge */}
          <div className="-mx-(--row-x) flex flex-col">
            {tools.map((tool) => (
              <ListItem
                key={tool.key}
                className="text-xs"
                disabled={tool.disabled}
                title={tool.title}
                onClick={tool.onClick}
              >
                {tool.icon}
                {tool.label}
              </ListItem>
            ))}
          </div>
        </div>,
      )}
      {section(
        t("playground.panel.prompt"),

        <Textarea
          id="system"
          aria-label={t("playground.params.system")}
          autoGrow
          rows={3}
          maxRows={12}
          value={system}
          onChange={(e) => setSystem(e.target.value)}
        />,
      )}
      {section(
        t("playground.panel.sampling"),
        <div className="space-y-4">
          <Field
            label={t("playground.params.temperature")}
            action={
              <span className="text-xs tabular-nums text-muted-foreground">
                {fixed(temperature, 1)}
              </span>
            }
          >
            <Slider
              label={t("playground.params.temperature")}
              value={[temperature]}
              onValueChange={(v) => setTemperature(v[0])}
              min={0}
              max={2}
              step={0.1}
            />
          </Field>
          <Field layout="row" label={t("playground.params.maxTokens")}>
            {/* not NumberInput: it cannot be emptied, and empty means "auto" */}
            <Input
              id="max-tokens"
              type="number"
              min={1}
              max={32768}
              className="w-36 text-right"
              placeholder={t("playground.params.maxTokensAuto")}
              value={maxTokens ?? ""}
              onChange={(e) =>
                setMaxTokens(
                  e.target.value === ""
                    ? null
                    : Math.max(1, Math.min(32768, Number(e.target.value) || 1)),
                )
              }
            />
          </Field>
          <PlaygroundSampling value={sampling} onChange={setSampling} />
          <Field
            label={t("playground.params.format")}
            hint={
              dialect === "messages"
                ? t("playground.params.noJson")
                : jsonMode === "json"
                  ? t("playground.params.jsonNote")
                  : undefined
            }
          >
            <SegmentedTray
              aria-label={t("playground.params.format")}
              value={jsonMode}
              onChange={setJsonMode}
              options={[
                { value: "text", label: t("playground.params.formatText") },
                { value: "json", label: "JSON" },
              ]}
            />
          </Field>
          <Field
            layout="row"
            label={t("playground.params.logprobs")}
            hint={
              dialect !== "chat"
                ? t("playground.params.logprobsOther")
                : logprobs
                  ? t("playground.params.logprobsNote")
                  : undefined
            }
          >
            <Switch
              label={t("playground.params.logprobs")}
              checked={logprobs}
              onCheckedChange={setLogprobs}
              disabled={dialect !== "chat"}
            />
          </Field>
          {model && !compare && (
            <PlaygroundModelDefault
              baseUrl={baseUrl}
              model={model}
              current={{
                temperature,
                maxTokens,
                ...(Object.keys(sampling).length ? { sampling } : {}),
                thinking:
                  thinking === "on" || thinking === "off" ? thinking : "auto",
              }}
            />
          )}
          {wide && compare && (
            <Suspense fallback={null}>
              <CompareSampling {...columnProps} />
            </Suspense>
          )}
          {wide && specNote}
        </div>,
      )}
    </div>
  );
}
