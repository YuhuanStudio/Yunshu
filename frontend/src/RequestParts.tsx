import { unitLabel } from "./unit-label";
import { ModelMultiPicker } from "./LazyModelPicker";
import { identityOf } from "./model-directory";
import { UNIT_KEYS, unitRate } from "./model-activity.ts";
import { has, t, tr } from "./i18n/index.ts";
import { number } from "./ui";

// The parts of the Models activity a request list shows: the usage and speed of a row and the model filter.
// Kept apart from ModelsActivity so the Requests page does not load the charts.

// i18n-keys: requests.unit.
const unitCountLabel = (id: string, n: number) =>
  has(`requests.unit.${id}`)
    ? tr(`requests.unit.${id}`, { n: number(n, id === "audio_s" ? 1 : 0) })
    : `${n} ${id}`;

/** What a non-text request measured ("32 items", "120 chars · 8.0 s audio"): the usage column of a request row. */
export function UnitsText({
  modality,
  units,
  tokens,
}: {
  modality?: string;
  units?: Record<string, number>;
  tokens?: number;
}) {
  if (!modality || !units) return null;
  const parts = UNIT_KEYS.filter((k) => units[k] != null && units[k] > 0).map(
    (k) => unitCountLabel(k, units[k]),
  );
  if (tokens) parts.push(unitCountLabel("tokens", tokens));
  return (
    <span data-testid="request-units" data-modality={modality}>
      {parts.length ? parts.join(" · ") : "—"}
    </span>
  );
}

/** The request's own speed in its family's unit, "—" when it could not be told. */
export function UnitRateText({
  modality,
  units,
}: {
  modality?: string;
  units?: Record<string, number>;
}) {
  const r = unitRate(modality, units);
  return (
    <span data-testid="request-unit-rate">
      {r ? `${number(r.value, r.digits)} ${unitLabel(r.unit)}` : "—"}
    </span>
  );
}

/** Models to show in a list: pick one or several from a searchable picker; nothing picked shows every model. Hidden with one model. */
const kindOf = (id: string): string => identityOf(id).kind ?? "";

export function ModelFilter({
  models,
  selected,
  onChange,
  className = "",
  reserve = false,
  always = false,
}: {
  models: readonly string[];
  selected: readonly string[];
  onChange: (next: string[]) => void;
  className?: string;
  /** Hold the filter's row while there is nothing to pick (it has a row of its own). */
  reserve?: boolean;
  /** Show the picker whatever there is to pick, so nothing beside it moves when the second model arrives. */
  always?: boolean;
}) {
  // On a row of its own the row is held while there is nothing to pick, so the filter arriving with the second
  // model's first request does not push the list down.
  if (!always && models.length < 2)
    return reserve ? (
      <div
        aria-hidden="true"
        className={`h-8 ${className}`}
        data-testid="request-model-filter-slot"
      />
    ) : null;
  return (
    <div
      className={`flex flex-wrap items-center gap-1.5 ${className}`}
      data-testid="request-model-filter"
    >
      <ModelMultiPicker
        label={t("requests.list.modelFilter")}
        models={models.map((id) => ({ id, kind: kindOf(id) }))}
        value={[...selected]}
        onChange={onChange}
        compact
        // the toolbar's 28 px row: the trigger is as tall as the controls around it, so the filter arriving moves nothing
        className={`w-full ${always ? "sm:w-[11rem]" : "sm:w-60"} [&_[data-yunui=picker-field]]:h-7 [&_[data-yunui=picker-field]]:px-3 [&_[data-yunui=picker-field]]:text-xs`}
      />
    </div>
  );
}
