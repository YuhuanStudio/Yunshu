import { useContext, useState } from "react";
import {
  Button,
  ChoiceCard,
  IconButton,
  Input,
  NumberInput,
  Picker,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  Switch,
  Textarea,
} from "@yuhuanowo/yunui";
import {
  GroupLabel,
  SettingRow,
  SettingsGroup,
} from "@yuhuanowo/yunui/patterns";
import {
  Hammer,
  ListChecks,
  Plus,
  Server,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  Zap,
} from "lucide-react";
import { t, tr, useLocale } from "../i18n/index.ts";
import { useLocalStore } from "../local-store.ts";
import { ModelPicker } from "../LazyModelPicker";
import { readDefault, writeDefault } from "../playground-defaults.ts";
import { THINKING, thinkingOf, type Preset } from "../playground-library.ts";
import { supportsChat } from "../ui";
import { notYet } from "../not-yet.ts";
import { providers, serviceOf } from "./catalog";
import { askRemove, GroupNote } from "./shared";
import { SettingsEngine } from "./live";
import { useTemplates } from "./templates.ts";

const POLICIES = [
  ["ask", ShieldCheck, "text-success"],
  ["risky", ShieldAlert, "text-warning"],
  ["auto", Zap, "text-error"],
] as const;

// only one choice each until a chat can take a default; anything else says so
const pickerWords = () => ({
  placeholder: t("providers.general.choose"),
  search: t("providers.general.search"),
  clearSearch: t("providers.general.clearSearch"),
  noResults: t("providers.noMatch"),
});

export default function General() {
  useLocale();
  const services = useLocalStore(providers);
  const row = (id: string) => (
    <SettingRow
      key={id}
      // i18n-keys: work.general.
      title={tr(`work.general.${id}`)}
      description={tr(`work.general.${id}Help`)}
      control={
        <Switch
          label={tr(`work.general.${id}`)}
          checked={false}
          onCheckedChange={notYet}
        />
      }
    />
  );
  const change = (v: string) => v !== "0" && notYet();
  return (
    <div className="space-y-7">
      <SettingsGroup title={t("work.general.defaults")}>
        <SettingRow
          title={t("providers.general.source")}
          description={t("providers.general.sourceHelp")}
          control={
            <Picker
              className="w-full @md:w-64"
              aria-label={t("providers.general.source")}
              value="0"
              searchable={services.length > 7}
              panelWidth="anchor"
              labels={pickerWords()}
              options={[
                t("providers.general.thisMac"),
                ...services.map(
                  (p) => p.name || serviceOf(p.service).name || p.url,
                ),
              ].map((label, i) => ({
                value: String(i),
                label,
                icon: <Server size={14} />,
              }))}
              onChange={change}
            />
          }
        />
        <ModelRows />
        <SettingRow
          title={t("work.general.default.mode")}
          control={
            <Picker
              className="w-full @md:w-64"
              aria-label={t("work.general.default.mode")}
              value="0"
              searchable={false}
              tooltip
              panelWidth="anchor"
              labels={pickerWords()}
              options={[
                {
                  value: "0",
                  label: t("work.general.default.modeNow"),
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
              onChange={change}
            />
          }
        />
        <SettingRow
          title={t("work.general.default.steps")}
          control={
            <NumberInput
              value={50}
              min={1}
              max={500}
              aria-label={t("work.general.default.steps")}
              onChange={notYet}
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
      <section>
        <GroupLabel
          title={t("work.general.policy")}
          description={t("work.general.policyHelp")}
        />
        <div className="grid gap-2 sm:grid-cols-3">
          {POLICIES.map(([id, Icon, tone]) => (
            <ChoiceCard
              key={id}
              selected={id === "ask"}
              title={
                <span className="flex items-center gap-2">
                  <Icon size={18} aria-hidden className={tone} />
                  {tr(`work.general.policy.${id}`)}
                </span>
              }
              description={tr(`work.general.policy.${id}Help`)}
              onClick={id === "ask" ? undefined : notYet}
            />
          ))}
        </div>
      </section>
      <SettingsGroup title={t("work.general.agent")}>
        {row("checkpoints")}
        <SettingRow
          title={t("providers.general.space")}
          description={t("providers.general.spaceNone")}
          control={
            <span className="flex flex-wrap items-center gap-2">
              <Button size="sm" variant="secondary" onClick={notYet}>
                {t("providers.general.clean")}
              </Button>
              <Button size="sm" variant="ghost" onClick={notYet}>
                {t("providers.general.clearAll")}
              </Button>
            </span>
          }
        />
        {["sandbox", "subagents", "map"].map(row)}
      </SettingsGroup>
      <SettingsGroup title={t("work.general.chat")}>
        {["titles", "taiwan", "notify"].map(row)}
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

/** The model a new chat answers with, and how hard it thinks: the effort is kept per model. */
function ModelRows() {
  const live = useContext(SettingsEngine);
  const models = (live?.engine.status?.models ?? []).filter(supportsChat);
  const model = (models.find((m) => m.loaded) ?? models[0])?.id ?? "";
  const base = live?.connection.baseUrl ?? "";
  const [, setRead] = useState(0);
  const saved = model ? readDefault(base, model) : null;
  const effort = thinkingOf(saved?.thinking);
  return (
    <>
      <SettingRow
        title={t("work.general.default.model")}
        control={
          <ModelPicker
            className="w-full @md:w-64"
            models={models}
            value={model}
            onChange={(next) => next !== model && notYet()}
            label={t("work.general.default.model")}
            align="end"
          />
        }
      />
      <SettingRow
        title={t("work.general.default.effort")}
        description={
          model
            ? t("providers.general.effortFor", { name: model })
            : t("providers.general.effortNoModel")
        }
        control={
          <Select
            value={effort === "on" ? "auto" : effort}
            disabled={!model}
            onValueChange={(next) => {
              writeDefault(base, model, {
                temperature: saved?.temperature ?? 0.7,
                maxTokens: saved?.maxTokens ?? null,
                ...(saved?.sampling ? { sampling: saved.sampling } : {}),
                thinking: thinkingOf(next),
              });
              setRead((n) => n + 1);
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
    </>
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
