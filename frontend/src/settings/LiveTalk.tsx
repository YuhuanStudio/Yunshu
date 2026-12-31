import { useEffect, useState } from "react";
import {
  Alert,
  Button,
  ChoiceCard,
  Picker,
  SegmentedSelect,
  Switch,
} from "@yuhuanowo/yunui";
import { SettingRow, SettingsGroup } from "@yuhuanowo/yunui/patterns";
import type { Connection } from "../api";
import { getLocale, t } from "../i18n/index.ts";
import { goneText } from "../default-gone.ts";
import { ModelPicker } from "../LazyModelPicker";
import { fitOf, type Fit } from "../live/live-fit";
import {
  CASCADE_VOICES,
  MODES,
  draws,
  duplexes,
  modelsFor,
  resolveChoice,
  rolesOf,
  waysFor,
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
import { parseVoices, voiceLabel } from "../studio/studio-lib";
import { getJson } from "../studio/studio-net";
import { modelLabel, type Engine } from "../ui";

const capital = (name: string) => name.charAt(0).toUpperCase() + name.slice(1);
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
  const ways = waysFor(models);
  // what each model row and the voice fall back to when nothing is chosen here
  const base = resolveChoice({}, models, setup.defaults);
  const [probe, setProbe] = useState<RealtimeProbe>(IDLE_PROBE);
  useEffect(() => {
    let live = true;
    void probeRealtime(connection, (p) => live && setProbe(p));
    return () => {
      live = false;
    };
  }, [connection]);
  // a model that listens while it speaks takes the turns itself: there is no button to hold
  const duplex =
    choice.mode === "omni" &&
    duplexes(models.find((m) => m.id === choice.omni));
  const unavailable =
    (probe.state === "error" || probe.state === "closed") &&
    probe.firstEventMs == null;

  const modelRow = (role: LiveRole) => {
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
            ) : undefined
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
      <SettingsGroup title={t("studio.live.way")}>
        <div
          role="group"
          aria-label={t("studio.live.way")}
          className="flex flex-col gap-2 py-3"
        >
          {MODES.map((mode) => {
            const has = ways.includes(mode);
            return (
              <ChoiceCard
                key={mode}
                // i18n-keys: studio.live.way.
                title={t(`studio.live.way.${mode}`)}
                // i18n-keys: studio.live.wayAbout.
                description={t(`studio.live.wayAbout.${mode}`)}
                selected={choice.mode === mode}
                onClick={() => change({ mode })}
                data-testid={`voice-way-${mode}`}
                disabledReason={
                  // i18n-keys: studio.live.wayNeeds.
                  has ? undefined : t(`studio.live.wayNeeds.${mode}`)
                }
                action={
                  has ? null : (
                    <Button asChild size="xs" variant="outline">
                      <a href="#/downloads">{t("studio.live.download")}</a>
                    </Button>
                  )
                }
              />
            );
          })}
        </div>
      </SettingsGroup>
      <SettingsGroup title={t("studio.live.models")}>
        {rolesOf(choice.mode).map(modelRow)}
        {choice.mode === "hear" && (
          <SettingRow
            title={t("studio.live.captionsModel")}
            control={
              <Picker
                className={WIDE}
                aria-label={t("studio.live.captionsModel")}
                value={choice.captions}
                onChange={(v: string) =>
                  change({ captions: v === base.captions ? undefined : v })
                }
                options={[
                  { value: "", label: t("studio.live.captionsNone") },
                  ...modelsFor(models, "asr").map((m) => ({
                    value: m.id,
                    label: modelLabel(m.id),
                  })),
                ]}
              />
            }
          />
        )}
        <Voice
          connection={connection}
          setup={setup}
          facts={probe.session}
          duplex={duplex}
        />
      </SettingsGroup>
      <SettingsGroup title={t("studio.live.turns")}>
        {!duplex && (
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
  duplex,
}: {
  duplex: boolean;
  connection: Connection;
  setup: LiveSetupState;
  /** What a Realtime session says of itself (`session.created`). */
  facts: Record<string, unknown> | null;
}) {
  const { saved, choice, change, models } = setup;
  const omni = choice.mode === "omni";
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
  // the engine's own list where it gives one: the duplex checkpoint's voices, the chosen speech model's voices
  const said = duplex
    ? names_(
        (facts?.x_yunshu_duplex as { voices?: unknown } | undefined)?.voices,
      )
    : facts?.x_yunshu_speech_model === choice.tts
      ? names_(facts?.x_yunshu_voices)
      : [];
  const names = said.length
    ? said
    : duplex
      ? ["alloy"]
      : omni
        ? voices.filter((v) => !v.custom).map((v) => v.id)
        : [...CASCADE_VOICES];
  const offered = [
    ...(names.length ? names : ["alloy"]).map((id) => ({
      value: id,
      label: capital(id),
    })),
    ...(omni ? [] : voices.filter((v) => v.custom)).map((v) => ({
      value: v.id,
      label: voiceLabel(v),
    })),
  ];
  return (
    <div data-testid="voice-voice">
      <SettingRow
        title={t("studio.live.voice")}
        control={
          <Picker
            className={WIDE}
            aria-label={t("studio.live.voice")}
            value={choice.voice}
            onChange={(voice: string) => change({ voice })}
            options={offered}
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
  const list = modelsFor(models, "think");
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
  const none = { value: "", label: t("studio.live.task.noAgent") };
  const ready = agents && agents.harnesses.length && agents.projects.length;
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
        {ready ? (
          <>
            <SettingRow
              title={t("studio.live.task.agent")}
              control={
                <Picker
                  className={WIDE}
                  aria-label={t("studio.live.task.agent")}
                  value={choice.harness}
                  onChange={(harness: string) => change({ harness })}
                  options={[none, ...agents.harnesses]}
                />
              }
            />
            {choice.harness && (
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
          </>
        ) : agents ? (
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
        ) : null}
      </SettingsGroup>
    </div>
  );
}
