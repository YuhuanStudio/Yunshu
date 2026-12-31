import { useEffect, useState } from "react";
import {
  Alert,
  Button,
  Picker,
  SegmentedSelect,
  Switch,
} from "@yuhuanowo/yunui";
import { SettingRow, SettingsGroup } from "@yuhuanowo/yunui/patterns";
import { Ban, CaptionsOff } from "lucide-react";
import type { Connection } from "../api";
import { getLocale, t } from "../i18n/index.ts";
import HarnessIcon from "../HarnessIcon";
import { goneText } from "../default-gone.ts";
import { ModelPicker } from "../LazyModelPicker";
import { fitOf, type Fit } from "../live/live-fit";
import {
  CASCADE_VOICES,
  draws,
  duplexes,
  hears,
  modelsFor,
  ownVoice,
  canSee,
  resolveChoice,
  thinkers,
  wantsCaptions,
  type LiveModel,
  type LiveRole,
} from "../live/live-models";
import {
  LiveUnload,
  useLiveChoice,
  type LiveSetupState,
} from "../live/LiveSetup";
import {
  IDLE_PROBE,
  probeRealtime,
  type RealtimeProbe,
} from "../realtime-probe";
import { LocalModelIcon, modelLabel, type Engine } from "../ui";
import { VoiceField } from "../voice/VoiceField";
import { useVoices } from "../voice/use-voices.ts";
import { bare, ownVoices } from "../voice/voices.ts";
import { voiceTitle } from "../voice/words.ts";

const WIDE = "w-full @md:w-64";

/** How a live conversation goes: what the call buttons start with. */
export default function Live({
  connection,
  engine,
}: {
  connection: Connection;
  engine: Engine;
}) {
  const setup = useLiveChoice(engine, connection);
  const { saved, choice, change, models, unload } = setup;
  // what each model row and the voice fall back to when nothing is chosen here
  const base = resolveChoice({}, models, setup.defaults);
  const main = models.find((m) => m.id === choice.main);
  const [probe, setProbe] = useState<RealtimeProbe>(IDLE_PROBE);
  useEffect(() => {
    let live = true;
    void probeRealtime(connection, (p) => live && setProbe(p));
    return () => {
      live = false;
    };
  }, [connection]);
  const unavailable =
    (probe.state === "error" || probe.state === "closed") &&
    probe.firstEventMs == null;

  const modelRow = (role: LiveRole, about?: string) => {
    const list = modelsFor(models, role);
    // i18n-keys: studio.live.role.
    const label = t(`studio.live.role.${role}`);
    const want = saved[role] || base[role];
    const lost = saved[role] && !list.some((m) => m.id === saved[role]);
    return (
      <div key={role} data-testid={`live-role-${role}`}>
        <SettingRow
          title={label}
          description={
            !list.length ? (
              <span data-testid={`voice-missing-${role}`}>
                {/* i18n-keys: studio.live.missing. */}
                {t(`studio.live.missing.${role}`)}{" "}
                <a className="underline" href="#/downloads">
                  {t("studio.live.download")}
                </a>
              </span>
            ) : lost || !choice[role] ? (
              <span className="text-warning">
                {goneText(modelLabel(want || (choice[role] ?? "")))}
              </span>
            ) : role === "main" && main && !canSee(main) ? (
              t("studio.live.cannotSee")
            ) : (
              about
            )
          }
          control={
            list.length ? (
              <ModelPicker
                className={WIDE}
                align="end"
                label={label}
                models={list}
                value={lost ? "" : choice[role]}
                onChange={(id) =>
                  change({ [role]: id === base[role] ? undefined : id })
                }
              />
            ) : null
          }
        />
      </div>
    );
  };

  return (
    <div className="space-y-7" data-testid="settings-live">
      {unavailable && (
        <div data-testid="voice-probe">
          <Alert variant="error">
            {t("studio.live.unavailable", { reason: probe.error ?? "" })}
          </Alert>
        </div>
      )}
      <SettingsGroup title={t("studio.live.models")}>
        {modelRow("main")}
        {main && !hears(main) && modelRow("asr", t("studio.live.asrWhy"))}
        {main && !ownVoice(main) && modelRow("tts", t("studio.live.ttsWhy"))}
        <Voice
          connection={connection}
          setup={setup}
          facts={probe.session}
          main={main}
        />
        {wantsCaptions(main) && (
          <div data-testid="live-captions">
            <SettingRow
              title={t("studio.live.captionsModel")}
              description={t("studio.live.captionsWhy")}
              control={
                <Picker
                  className={WIDE}
                  aria-label={t("studio.live.captionsModel")}
                  value={choice.captions}
                  onChange={(v: string) =>
                    change({ captions: v === base.captions ? undefined : v })
                  }
                  options={[
                    {
                      value: "",
                      label: t("studio.live.captionsNone"),
                      icon: <CaptionsOff size={16} />,
                    },
                    ...modelsFor(models, "asr").map((m) => ({
                      value: m.id,
                      label: modelLabel(m.id),
                      icon: <LocalModelIcon id={m.id} size={20} />,
                    })),
                  ]}
                />
              }
            />
          </div>
        )}
      </SettingsGroup>
      <SettingsGroup title={t("studio.live.turns")}>
        {!duplexes(main) && (
          <SettingRow
            title={t("studio.live.turns")}
            control={
              <SegmentedSelect
                aria-label={t("studio.live.turns")}
                value={choice.hold ? "hold" : "free"}
                onChange={(v) => change({ hold: v === "hold" })}
                options={(["free", "hold"] as const).map((value) => ({
                  value,
                  // i18n-keys: studio.live.turns.
                  label: t(`studio.live.turns.${value}`),
                }))}
              />
            }
          />
        )}
        <SettingRow
          title={t("studio.live.memory.use")}
          description={
            <a className="underline" href="#/notes">
              {t("studio.live.memory.open")}
            </a>
          }
          control={
            <Switch
              label={t("studio.live.memory.use")}
              checked={choice.memory}
              onCheckedChange={(memory) => change({ memory })}
              data-testid="voice-memory"
            />
          }
        />
      </SettingsGroup>
      <Background connection={connection} setup={setup} />
      <LiveUnload unload={unload} />
    </div>
  );
}

const names_ = (v: unknown) => (Array.isArray(v) ? (v as string[]) : []);

function Voice({
  connection,
  setup,
  facts,
  main,
}: {
  connection: Connection;
  setup: LiveSetupState;
  /** What a Realtime session says of itself (`session.created`). */
  facts: Record<string, unknown> | null;
  main: LiveModel | undefined;
}) {
  const { choice, change } = setup;
  const own = ownVoice(main);
  const listed = useVoices(connection, (own ? main?.id : choice.tts) ?? "");
  // the engine's own list where it gives one: the model's card, else the chosen speech model's in the session
  const said = own
    ? [...(main?.card?.voices ?? [])]
    : facts?.x_yunshu_speech_model === choice.tts
      ? names_(facts?.x_yunshu_voices)
      : [];
  const known = (id: string) => listed?.find((v) => v.id === id) ?? bare(id);
  const offers = own
    ? ownVoices(listed, said)
    : said.length
      ? [
          ...said.map(known),
          ...(listed ?? []).filter((v) => v.custom && !said.includes(v.id)),
        ]
      : listed?.length
        ? listed
        : CASCADE_VOICES.map(bare);
  const names = offers.map((v) => voiceTitle(v));
  return (
    <div data-testid="voice-voice">
      <SettingRow
        stack
        title={t("studio.live.voice")}
        description={
          own && main && names.length ? (
            <span data-testid="voice-own">
              {t("studio.live.voiceOwn", {
                model: modelLabel(main.id),
                voices: new Intl.ListFormat(getLocale()).format(names),
              })}
            </span>
          ) : undefined
        }
        control={
          <VoiceField
            className="w-full @md:w-80"
            connection={connection}
            model={(own ? main?.id : choice.tts) ?? ""}
            voices={offers}
            value={choice.voice}
            onChange={(voice) => change({ voice })}
            label={t("studio.live.voice")}
          />
        }
      />
    </div>
  );
}

/** What may be handed to the background, and to whom. */
function Background({
  connection,
  setup,
}: {
  connection: Connection;
  setup: LiveSetupState;
}) {
  const { saved, choice, change, models, agents } = setup;
  const list = thinkers(models);
  // local models are not offered until a run has shown one answering beside a talk (the page sends its request as one
  // that can wait, and a call that is being spoken holds such a request back); one already chosen stays shown
  const helpers = list.filter((m) => m.id === choice.helper);
  const image = models.find(draws);
  // whether the picture model fits now is said before anything is asked of it
  const [fit, setFit] = useState<Fit | null>(null);
  const ask = choice.draw && image && !image.loaded ? image.id : "";
  useEffect(() => {
    setFit(null);
    if (!ask) return;
    let live = true;
    void fitOf(connection, ask).then((f) => live && setFit(f));
    return () => {
      live = false;
    };
  }, [connection, ask]);
  const room =
    fit?.verdict === "wont_fit"
      ? t("studio.live.task.noRoom", { model: modelLabel(ask) })
      : fit?.wouldEvict.length
        ? t("studio.live.task.wouldUnload", {
            model: modelLabel(ask),
            others: new Intl.ListFormat(getLocale()).format(
              fit.wouldEvict.map(modelLabel),
            ),
          })
        : null;
  // an agent works in a project: without one it cannot be offered
  const harnesses = agents?.projects.length ? agents.harnesses : [];
  const picked = choice.helper
    ? `model:${choice.helper}`
    : choice.harness && harnesses.length
      ? `agent:${choice.harness}`
      : "";
  const pickHelper = (v: string) => {
    const agent = v.startsWith("agent:") ? v.slice(6) : "";
    change({
      harness: agent,
      helper: v.startsWith("model:") ? v.slice(6) : "",
      ...(agent && !choice.project
        ? { project: agents?.projects[0]?.value ?? "" }
        : {}),
    });
  };
  const lost = !!saved.task && !list.some((m) => m.id === saved.task);
  return (
    <div data-testid="voice-task-setup">
      <SettingsGroup
        title={t("studio.live.task.setup")}
        footer={t("studio.live.task.about")}
      >
        <SettingRow
          title={t("studio.live.task.web")}
          control={
            <Switch
              label={t("studio.live.task.web")}
              checked={choice.web}
              onCheckedChange={(web) => change({ web })}
            />
          }
        />
        {image && (
          <SettingRow
            title={t("studio.live.task.draw")}
            description={
              room ? (
                <span className="text-error" data-testid="voice-draw-room">
                  {room}
                </span>
              ) : (
                modelLabel(image.id)
              )
            }
            control={
              <Switch
                label={t("studio.live.task.draw")}
                checked={choice.draw}
                onCheckedChange={(draw) => change({ draw })}
              />
            }
          />
        )}
        {choice.web && list.length > 0 && (
          <SettingRow
            title={t("studio.live.task.model")}
            description={
              lost ? (
                <span className="text-warning">
                  {goneText(modelLabel(saved.task!))}
                </span>
              ) : undefined
            }
            control={
              <ModelPicker
                className={WIDE}
                align="end"
                label={t("studio.live.task.model")}
                models={list}
                value={choice.task}
                onChange={(task) => change({ task })}
              />
            }
          />
        )}
        {(harnesses.length > 0 || helpers.length > 0) && (
          <div data-testid="voice-helper">
            <SettingRow
              title={t("studio.live.task.agent")}
              control={
                <Picker
                  className={WIDE}
                  aria-label={t("studio.live.task.agent")}
                  value={picked}
                  onChange={pickHelper}
                  options={[
                    {
                      value: "",
                      label: t("studio.live.task.noAgent"),
                      icon: <Ban size={16} />,
                    },
                    ...harnesses.map((h) => ({
                      value: `agent:${h.value}`,
                      label: h.label,
                      icon: <HarnessIcon id={h.value} />,
                    })),
                    ...helpers.map((m) => ({
                      value: `model:${m.id}`,
                      label: modelLabel(m.id),
                      icon: <LocalModelIcon id={m.id} size={20} />,
                    })),
                  ]}
                />
              }
            />
          </div>
        )}
        {picked.startsWith("agent:") && agents && (
          <SettingRow
            title={t("studio.live.task.project")}
            control={
              <Picker
                className={WIDE}
                aria-label={t("studio.live.task.project")}
                value={choice.project}
                onChange={(project: string) => change({ project })}
                options={agents.projects}
              />
            }
          />
        )}
        {agents && !harnesses.length && (
          <p
            className="text-muted-foreground m-0 py-3 text-xs"
            data-testid="voice-no-agent"
          >
            {t(
              agents.harnesses.length
                ? "studio.live.task.noProject"
                : "studio.live.task.noHarness",
            )}{" "}
            <a className="underline" href="#/agent">
              {t("studio.live.task.agentOpen")}
            </a>
          </p>
        )}
      </SettingsGroup>
    </div>
  );
}
