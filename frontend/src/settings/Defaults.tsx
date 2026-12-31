import { useEffect, useState } from "react";
import {
  Picker,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@yuhuanowo/yunui";
import { SettingRow, SettingsGroup } from "@yuhuanowo/yunui/patterns";
import type { Connection } from "../api";
import {
  candidates,
  defaultVoice,
  modelFor,
  saveDefault,
  TASK_GROUPS,
  type Task,
} from "../default-models.ts";
import { t, tr, useLocale } from "../i18n/index.ts";
import { ModelPicker } from "../LazyModelPicker";
import { useModelCards } from "../model-takes.ts";
import { readDefault, writeDefault } from "../playground-defaults.ts";
import { THINKING, thinkingOf } from "../playground-library.ts";
import { parseVoices, voiceLabel } from "../studio/studio-lib";
import { getJson } from "../studio/studio-net";
import { modelLabel, type Engine } from "../ui";

/** What to search the download page for when no model can do the task. */
const SEARCH: Record<Task, string> = {
  chat: "instruct 4bit",
  agent: "coder instruct",
  title: "instruct 4bit",
  translate: "instruct 4bit",
  search: "instruct 4bit",
  draw: "flux mlx",
  icon: "flux mlx",
  edit: "image edit mlx",
  video: "wan mlx",
  speak: "kokoro",
  transcribe: "whisper mlx",
  ocr: "ocr mlx",
  embed: "embedding mlx",
  rerank: "reranker mlx",
};

/** One row per task: the model it starts with when nothing was picked in the place itself. */
export default function Defaults({
  connection,
  engine,
}: {
  connection: Connection;
  engine: Engine;
}) {
  useLocale();
  const [, setRead] = useState(0);
  const changed = () => setRead((n) => n + 1);
  const models = engine.status?.models ?? [];
  const cards = useModelCards(connection, models);
  const base = connection.baseUrl;

  const row = (task: Task) => {
    const list = candidates(task, models, cards);
    const now = modelFor(base, task, models, cards);
    // i18n-keys: defaults.use.
    const use = tr(`defaults.use.${task}`);
    return (
      <SettingRow
        key={task}
        title={
          // i18n-keys: defaults.task.
          <span data-testid={`default-${task}`}>
            {tr(`defaults.task.${task}`)}
          </span>
        }
        description={
          !list.length ? (
            <>
              {t("defaults.none")}{" "}
              <a
                className="underline"
                href={`#/downloads?search=${encodeURIComponent(SEARCH[task])}`}
              >
                {t("defaults.download")}
              </a>
            </>
          ) : now.gone ? (
            <span className="text-warning">
              {t("defaults.gone", { model: modelLabel(now.gone) })}
            </span>
          ) : now.model && !now.model.loaded ? (
            t("defaults.load", { use })
          ) : (
            use
          )
        }
        control={
          list.length ? (
            <ModelPicker
              className="w-full @md:w-64"
              align="end"
              label={tr(`defaults.task.${task}`)}
              models={list}
              value={now.model?.id ?? ""}
              onChange={(id) => {
                saveDefault(base, task, id);
                // an empty chat behind this window follows at once
                if (task === "chat")
                  dispatchEvent(new Event("yunshu-chat-model"));
                changed();
              }}
            />
          ) : null
        }
      />
    );
  };

  const chatModel = modelFor(base, "chat", models, cards).model?.id;

  return (
    <div className="space-y-7" data-testid="settings-defaults">
      {/* i18n-keys: defaults.group. */}
      {(Object.keys(TASK_GROUPS) as (keyof typeof TASK_GROUPS)[]).map((g) => (
        <SettingsGroup key={g} title={tr(`defaults.group.${g}`)}>
          {TASK_GROUPS[g].flatMap((task) => [
            row(task),
            task === "chat" && (
              <Effort
                key="effort"
                base={base}
                model={chatModel}
                onChange={changed}
              />
            ),
            task === "speak" && (
              <Voice key="voice" connection={connection} onChange={changed} />
            ),
          ])}
        </SettingsGroup>
      ))}
    </div>
  );
}

/** How hard the new chat's model thinks: kept per model. */
function Effort({
  base,
  model,
  onChange,
}: {
  base: string;
  model?: string;
  onChange: () => void;
}) {
  const saved = model ? readDefault(base, model) : null;
  const effort = thinkingOf(saved?.thinking);
  return (
    <SettingRow
      title={t("work.general.default.effort")}
      description={
        model
          ? t("providers.general.effortFor", { name: modelLabel(model) })
          : t("providers.general.effortNoModel")
      }
      control={
        <Select
          value={effort === "on" ? "auto" : effort}
          disabled={!model}
          onValueChange={(next) => {
            writeDefault(base, model!, {
              temperature: saved?.temperature ?? 0.7,
              maxTokens: saved?.maxTokens ?? null,
              ...(saved?.sampling ? { sampling: saved.sampling } : {}),
              thinking: thinkingOf(next),
            });
            onChange();
          }}
        >
          <SelectTrigger
            className="w-full @md:w-64"
            aria-label={t("work.general.default.effort")}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {THINKING.map((id) => (
              <SelectItem key={id} value={id}>
                {/* i18n-keys: providers.general.effort. */}
                {tr(`providers.general.effort.${id}`)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      }
    />
  );
}

function Voice({
  connection,
  onChange,
}: {
  connection: Connection;
  onChange: () => void;
}) {
  const [voices, setVoices] = useState<ReturnType<typeof parseVoices>>([]);
  useEffect(() => {
    let live = true;
    getJson<unknown>(connection, "/audio/voices").then(
      (p) => live && setVoices(parseVoices(p)),
      () => {},
    );
    return () => {
      live = false;
    };
  }, [connection]);
  const now = defaultVoice(connection.baseUrl, voices);
  return (
    <SettingRow
      title={<span data-testid="default-voice">{t("defaults.voice")}</span>}
      description={
        now.gone ? (
          <span className="text-warning">
            {t("defaults.gone", { model: now.gone })}
          </span>
        ) : (
          t("defaults.voiceUse")
        )
      }
      control={
        <Picker
          className="w-full @md:w-64"
          aria-label={t("defaults.voice")}
          value={now.voice ?? ""}
          panelWidth="anchor"
          options={voices.map((v) => ({ value: v.id, label: voiceLabel(v) }))}
          onChange={(v: string) => {
            saveDefault(connection.baseUrl, "voice", v);
            onChange();
          }}
        />
      }
    />
  );
}
