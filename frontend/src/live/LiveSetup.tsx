import { useEffect, useMemo, useState } from "react";
import { Alert } from "@yuhuanowo/yunui";
import { listHarnesses, listProjects } from "./agent-wire";
import type { Connection } from "../api";
import { getLocale, t } from "../i18n/index.ts";
import { modelLabel, type Engine } from "../ui";
import {
  answering,
  canSee,
  loadChoice,
  missingRoles,
  modelsFor,
  resolveChoice,
  goneFor,
  saveChoice,
  toUnload,
  type LiveChoice,
  type LiveDefaults,
  type LiveRole,
} from "./live-models";
import { modelFor, savedDefault, type Task } from "../default-models.ts";
import { goneText } from "../default-gone.ts";
import {
  useModelCards,
  type ModelRow,
  type ModelSays,
} from "../model-takes.ts";

const NONE: never[] = [];

/** The console's default models that live conversation follows, by name (a gone one too). */
export function liveDefaults(
  base: string,
  models: readonly ModelRow[],
  cards: ReadonlyMap<string, ModelSays>,
): LiveDefaults {
  const of = (task: Task) => {
    const { model, gone } = modelFor(base, task, models, cards);
    return model?.id ?? gone;
  };
  return {
    chat: of("chat"),
    speak: of("speak"),
    transcribe: of("transcribe"),
    search: of("search"),
    voice: savedDefault(base, "voice"),
  };
}

/**
 * The person's choice of models, kept in the browser. `prefer` is the model a chat already talks to: it answers here
 * too, whatever was chosen last.
 */
export function useLiveChoice(
  engine: Engine,
  connection: Connection,
  prefer?: string,
) {
  const models = engine.status?.models ?? NONE;
  const [saved, setSaved] = useState<Partial<LiveChoice>>(() => {
    const kept = loadChoice();
    const is = (role: LiveRole) =>
      modelsFor(models, role).some((m) => m.id === prefer);
    if (prefer && is("omni")) return { ...kept, mode: "omni", omni: prefer };
    if (kept.mode === "hear")
      return prefer && is("hear") ? { ...kept, hear: prefer } : kept;
    // the way chosen in settings stands: the chat's model only answers in it
    if (prefer && is("think") && kept.mode !== "omni")
      return { ...kept, mode: "combo", think: prefer };
    return kept;
  });
  // what each model can do is read from its card: the choice is worked out again when the cards arrive
  const cards = useModelCards(connection, models);
  const { choice, defaults } = useMemo(() => {
    const defaults = liveDefaults(connection.baseUrl, models, cards);
    return { defaults, choice: resolveChoice(saved, models, defaults) };
  }, [saved, models, cards, connection.baseUrl]);
  const gone = goneFor(choice.mode, saved, models, defaults);
  const change = (patch: Partial<LiveChoice>) => {
    setSaved((was) => ({ ...was, ...patch }));
    saveChoice({ ...loadChoice(), ...patch });
  };
  const agents = useAgents(connection);
  // an agent is the normal way for work of several steps: the first one, until the person chooses
  useEffect(() => {
    const [harness] = agents?.harnesses ?? [];
    const [project] = agents?.projects ?? [];
    if (harness && project && loadChoice().harness === undefined)
      change({ harness: harness.value, project: project.value });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [agents]);
  // the roles no task default covers are named once, as the others are
  useEffect(() => {
    const kept = loadChoice();
    if (!cards.size) return;
    for (const role of ["hear", "omni"] as const)
      if (!kept[role] && choice[role]) change({ [role]: choice[role] });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cards, choice.hear, choice.omni]);
  const empty = missingRoles(choice);
  // a role left empty because its model is gone is told as that, not as having none
  const missing = empty.filter((role) => !modelsFor(models, role).length);
  return {
    models,
    saved,
    choice,
    change,
    missing,
    agents,
    gone,
    defaults,
    unload: empty.length ? [] : toUnload(choice, models),
    /** Whether the answering model sees pictures. */
    sees: canSee(models.find((m) => m.id === answering(choice))),
    ready: !!engine.status && !empty.length && !gone.length && agents !== null,
  };
}

/** The agents installed and the folders one may work in; null while asking. */
function useAgents(connection: Connection) {
  const [agents, setAgents] = useState<{
    harnesses: { value: string; label: string }[];
    projects: { value: string; label: string }[];
  } | null>(null);
  useEffect(() => {
    let live = true;
    Promise.all([listHarnesses(connection), listProjects(connection)])
      .then(([h, p]) => {
        if (live)
          setAgents({
            harnesses: h.data
              .filter((x) => x.installed)
              .map((x) => ({ value: x.harness, label: x.label })),
            projects: p.projects.map((x) => ({
              value: x.path,
              label: x.name,
            })),
          });
      })
      .catch(() => live && setAgents({ harnesses: [], projects: [] }));
    return () => {
      live = false;
    };
  }, [connection]);
  return agents;
}

export type LiveSetupState = ReturnType<typeof useLiveChoice>;

/** What stands between the button and the call: shown only when there is something to say. */
export function LiveAsk({ setup }: { setup: LiveSetupState }) {
  const { missing, gone, unload } = setup;
  return (
    <>
      {gone.map((id) => (
        <div data-testid="voice-gone" key={id}>
          <Alert variant="warning">{goneText(modelLabel(id))}</Alert>
        </div>
      ))}
      {missing.map((role) => (
        <div data-testid={`voice-missing-${role}`} key={role}>
          <Alert variant="warning">
            {/* i18n-keys: studio.live.missing. */}
            {t(`studio.live.missing.${role}`)}
          </Alert>
        </div>
      ))}
      <LiveUnload unload={unload} />
      <a className="text-sm underline" href="#/settings/live">
        {t("studio.live.settings")}
      </a>
    </>
  );
}

/** The loaded models that will be unloaded for the chosen ones. */
export function LiveUnload({ unload }: { unload: LiveSetupState["unload"] }) {
  if (!unload.length) return null;
  return (
    <div data-testid="voice-unload">
      <Alert variant="warning">
        {t("studio.live.unload", {
          models: new Intl.ListFormat(getLocale()).format(
            unload.map((m) => modelLabel(m.id)),
          ),
        })}
      </Alert>
    </div>
  );
}
