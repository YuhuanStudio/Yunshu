import { t } from "./i18n/index.ts";
import { useEffect, useState } from "react";
import {
  Button,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@yuhuanowo/yunui";
import { ModelPicker } from "./ModelPicker";
import { SettingRow, SettingsGroup } from "@yuhuanowo/yunui/patterns";
import { warmupModel, type Connection } from "./api";
import { runsAlone, type Engine } from "./ui";
import type { Perform } from "./Models";
export function ModelLeaseSettings({
  connection,
  engine,
  perform,
  busy,
}: {
  connection: Connection;
  engine: Engine;
  perform: Perform;
  busy: boolean;
}) {
  const eligible = (engine.status?.models ?? []).filter(
    (model) => !model.pinned && runsAlone(model),
  );
  const [model, setModel] = useState(""),
    [keepAlive, setKeepAlive] = useState("5m");
  useEffect(() => {
    if (!eligible.some((item) => item.id === model))
      setModel(eligible[0]?.id ?? "");
  }, [engine.status?.models, model]);
  return (
    <SettingsGroup
      title={t("models.lease.title")}
      footer={t("models.lease.description")}
    >
      <SettingRow
        title={t("models.lease.model")}
        description={t("models.lease.modelHint")}
        control={
          <ModelPicker
            label={t("models.lease.modelAria")}
            models={eligible}
            value={model}
            onChange={setModel}
            className="w-full sm:w-72"
          />
        }
      />
      <SettingRow
        title={t("models.lease.idle")}
        description={t("models.lease.idleHint")}
        control={
          <Select value={keepAlive} onValueChange={setKeepAlive}>
            <SelectTrigger aria-label={t("models.lease.idle")} className="w-40">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {[
                ["5m", t("models.lease.5m")],
                ["15m", t("models.lease.15m")],
                ["1h", t("models.lease.1h")],
                ["-1", t("models.lease.forever")],
              ].map(([value, label]) => (
                <SelectItem key={value} value={value}>
                  {label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        }
      />
      <div className="flex flex-wrap items-center gap-3 py-3">
        <Button
          size="sm"
          disabled={!model || busy || engine.phase !== "online"}
          onClick={() =>
            void perform(`warmup:${model}`, () =>
              warmupModel(connection, {
                model,
                keep_alive: keepAlive === "-1" ? -1 : keepAlive,
                max_tokens: 1,
              }),
            )
          }
        >
          {t("models.lease.apply")}
        </Button>
        {!eligible.length && (
          <span className="text-xs text-muted-foreground">
            {t("models.lease.none")}
          </span>
        )}
      </div>
    </SettingsGroup>
  );
}
