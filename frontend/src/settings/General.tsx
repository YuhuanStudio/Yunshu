import { useContext, useState } from "react";
import {
  Button,
  IconButton,
  Input,
  NumberInput,
  Picker,
  Switch,
  Textarea,
} from "@yuhuanowo/yunui";
import { SettingRow, SettingsGroup } from "@yuhuanowo/yunui/patterns";
import { Hammer, ListChecks, Plus, Trash2 } from "lucide-react";
import { t, tr, useLocale } from "../i18n/index.ts";
import { useLocalStore } from "../local-store.ts";
import { agentSettings, chatPrefs } from "../chat-prefs.ts";
import {
  askNotifyPermission,
  mayNotify,
  type NotifyRefusal,
} from "../system-notify.ts";
import { type Preset } from "../playground-library.ts";
import { askRemove, GroupNote } from "./shared";
import { SettingsEngine } from "./live";
import { useTemplates } from "./templates.ts";

const pickerWords = () => ({
  placeholder: t("providers.general.choose"),
  search: t("providers.general.search"),
  clearSearch: t("providers.general.clearSearch"),
  noResults: t("providers.noMatch"),
});

export default function General() {
  useLocale();
  const prefs = useLocalStore(chatPrefs);
  const agent = agentSettings(prefs);
  // what the agent page sends when a session starts; each help text names the agents that act on it
  const agentRow = (
    id: "sandbox" | "subagents" | "map",
    checked: boolean,
    key: "sandbox" | "subagents" | "projectMap",
  ) => (
    <SettingRow
      key={id}
      // i18n-keys: work.general.
      title={tr(`work.general.${id}`)}
      description={tr(`work.general.${id}Help`)}
      control={
        <Switch
          label={tr(`work.general.${id}`)}
          checked={checked}
          onCheckedChange={(on) => chatPrefs.set((p) => ({ ...p, [key]: on }))}
        />
      }
    />
  );
  const [refused, setRefused] = useState<NotifyRefusal | null>(null);
  const notify = async (on: boolean) => {
    const no = on ? await askNotifyPermission() : null;
    setRefused(no);
    chatPrefs.set((p) => ({ ...p, notify: on && !no }));
  };
  return (
    <div className="space-y-7">
      <SettingsGroup title={t("work.general.work")}>
        <SettingRow
          title={t("work.general.default.mode")}
          control={
            <Picker
              className="w-full @md:w-64"
              aria-label={t("work.general.default.mode")}
              value={prefs.agentMode}
              searchable={false}
              tooltip
              panelWidth="anchor"
              labels={pickerWords()}
              options={[
                {
                  value: "build",
                  label: t("work.mode.build"),
                  description: t("providers.general.modeBuildHelp"),
                  icon: <Hammer size={14} />,
                },
                {
                  value: "plan",
                  label: t("providers.general.modePlan"),
                  description: t("providers.general.modePlanHelp"),
                  icon: <ListChecks size={14} />,
                },
              ]}
              onChange={(v) =>
                chatPrefs.set((p) => ({
                  ...p,
                  agentMode: v === "plan" ? "plan" : "build",
                }))
              }
            />
          }
        />
        <SettingRow
          title={t("work.general.default.steps")}
          description={t("work.general.default.stepsHelp")}
          control={
            <NumberInput
              value={agent.max_steps}
              min={1}
              max={500}
              aria-label={t("work.general.default.steps")}
              onChange={(maxSteps) =>
                maxSteps && chatPrefs.set((p) => ({ ...p, maxSteps }))
              }
            />
          }
        />
      </SettingsGroup>
      <Templates />
      <SettingsGroup title={t("providers.general.web")}>
        <SettingRow
          title={t("providers.general.webSearch")}
          description={t("providers.general.webSearchHelp")}
          control={<WebSearchSwitch />}
        />
      </SettingsGroup>
      <SettingsGroup title={t("work.general.agent")}>
        {agentRow("sandbox", agent.sandbox, "sandbox")}
        {agentRow("subagents", agent.subagents, "subagents")}
        {agentRow("map", agent.project_map, "projectMap")}
      </SettingsGroup>
      <SettingsGroup title={t("work.general.chat")}>
        <SettingRow
          title={t("work.general.titles")}
          description={t("work.general.titlesHelp")}
          control={
            <Switch
              label={t("work.general.titles")}
              checked={prefs.titles}
              onCheckedChange={(titles) =>
                chatPrefs.set((p) => ({ ...p, titles }))
              }
            />
          }
        />
        <SettingRow
          title={t("work.general.taiwan")}
          description={t("work.general.taiwanHelp")}
          control={
            <Switch
              label={t("work.general.taiwan")}
              checked={!!prefs.taiwan}
              onCheckedChange={(taiwan) =>
                chatPrefs.set((p) => ({ ...p, taiwan }))
              }
            />
          }
        />
        <SettingRow
          title={t("work.general.notify")}
          description={
            refused ? (
              <span role="alert" className="text-error">
                {/* i18n-keys: work.notify.refused. */}
                {tr(`work.notify.refused.${refused}`)}
              </span>
            ) : (
              t("work.general.notifyHelp")
            )
          }
          control={
            <Switch
              label={t("work.general.notify")}
              checked={prefs.notify && mayNotify()}
              onCheckedChange={(on) => void notify(on)}
            />
          }
        />
      </SettingsGroup>
    </div>
  );
}

const WEB_SEARCH = "yunshu.console.playground.webSearch";

/** The chat box's own web search switch: the same setting, on unless turned off. */
function WebSearchSwitch() {
  const [on, setOn] = useState(() => {
    try {
      return localStorage.getItem(WEB_SEARCH) !== "0";
    } catch {
      return true;
    }
  });
  return (
    <Switch
      label={t("providers.general.webSearch")}
      checked={on}
      onCheckedChange={(next) => {
        setOn(next);
        try {
          localStorage.setItem(WEB_SEARCH, next ? "1" : "0");
          // the chat behind this window follows at once
          dispatchEvent(new Event("yunshu-web-search"));
        } catch {
          /* this window keeps it until it closes */
        }
      }}
    />
  );
}

/** System prompts the person keeps, edited where they stand: the chat page's saved presets. */
function Templates() {
  const live = useContext(SettingsEngine);
  const { presets, stored, add, update, remove } = useTemplates(
    live?.connection.baseUrl ?? "",
  );
  const [added, setAdded] = useState<string | null>(null);
  const ask = async (x: Preset) => {
    if (x.system.trim() && !(await askRemove(x.name))) return;
    remove(x.id);
  };
  return (
    <SettingsGroup
      title={t("work.general.prompts")}
      action={<GroupNote>{t("work.general.promptsHelp")}</GroupNote>}
    >
      <div className="flex flex-col gap-3 py-3">
        {presets?.map((x) => (
          <div key={x.id} className="flex flex-col gap-1.5">
            <div className="flex items-center gap-2">
              <Input
                className="min-w-0 flex-1"
                aria-label={t("providers.name")}
                defaultValue={x.name}
                maxLength={80}
                spellCheck={false}
                autoFocus={x.id === added}
                onFocus={(e) => x.id === added && e.target.select()}
                onBlur={(e) => {
                  const name =
                    e.target.value.trim() || t("providers.general.newTemplate");
                  e.target.value = name;
                  if (name !== x.name) update(x.id, { name });
                }}
              />
              <IconButton
                size="sm"
                label={t("providers.general.removeTemplate", { name: x.name })}
                icon={<Trash2 />}
                onClick={() => void ask(x)}
              />
            </div>
            <Textarea
              rows={2}
              aria-label={t("providers.general.templateText")}
              placeholder={t("providers.general.templateText")}
              defaultValue={x.system}
              spellCheck={false}
              onBlur={(e) => {
                if (e.target.value !== x.system)
                  update(x.id, { system: e.target.value });
              }}
            />
          </div>
        ))}
        {presets && !presets.length && (
          <p className="m-0 text-xs text-muted-foreground">
            {t("work.general.promptsNone")}
          </p>
        )}
        {!stored && (
          <p role="alert" className="m-0 text-xs text-error">
            {t("providers.general.notStored")}
          </p>
        )}
        <div>
          <Button
            size="sm"
            variant="secondary"
            disabled={!presets}
            onClick={() => setAdded(add(t("providers.general.newTemplate")))}
          >
            <Plus size={14} />
            {t("work.general.promptsAdd")}
          </Button>
        </div>
      </div>
    </SettingsGroup>
  );
}
