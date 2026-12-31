import { useMemo, type ReactNode } from "react";
import {
  CapabilityIcon,
  getModelDeveloperId,
  getProviderName,
} from "@yuhuanowo/yunui/model";
import {
  ModelMultiSelect,
  ModelSelect,
  type ModelSelectFilter,
  type ModelSelectOption,
} from "@yuhuanowo/yunui/pickers";
import { StatusIndicator } from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";
import { localStore, useLocalStore } from "./local-store.ts";
import { ModelModalities } from "./ModelModalities";
import { identityOf, modalitiesOf, useModelDirectory } from "./model-directory";
import { LocalModelIcon, number, type Model } from "./ui";

/** Minimum a picker needs of a model: the id, and optionally whether it is loaded and how big it is. */
export type PickableModel = Pick<Model, "id" | "kind"> &
  Partial<Pick<Model, "loaded" | "size_gb">>;

export interface PickerOptionRules {
  /** A reason a model cannot be chosen (shown as its detail, row disabled), or undefined. */
  disabledReason?: (m: PickableModel) => string | undefined;
}

/** Options for YunUI's ModelSelect / ModelMultiSelect: icon, display name, the id under it, modality glyphs, size. */
export function modelOptions(
  models: PickableModel[],
  rules: PickerOptionRules = {},
): ModelSelectOption[] {
  const rows = models.map((m): ModelSelectOption => {
    const identity = identityOf(m.id);
    // The engine's developer groups the list; YunUI's table only when the engine reports none.
    const developer = identity.developer
      ? identity.developer.toLowerCase()
      : getModelDeveloperId(m.id);
    const reason = rules.disabledReason?.(m);
    return {
      id: m.id,
      label: identity.name,
      group: developer,
      groupLabel: identity.developer ?? getProviderName(developer),
      searchText: [m.id, m.kind, identity.developer, identity.family]
        .filter(Boolean)
        .join(" "),
      icon: <LocalModelIcon id={m.id} size={20} />,
      groupIcon: <LocalModelIcon id={m.id} size={16} />,
      badges: <ModelModalities identity={identity} />,
      detail: <span className="font-mono text-xs">{m.id}</span>,
      meta: reason ? (
        <span className="text-xs text-muted-foreground">{reason}</span>
      ) : (
        <span className="inline-flex items-center gap-1.5 tabular-nums">
          {m.loaded && (
            <StatusIndicator
              role="img"
              status="online"
              aria-label={t("playground.picker.loaded")}
              title={t("playground.picker.loaded")}
            />
          )}
          {m.size_gb != null &&
            t("models.picker.sizeGb", { gb: number(m.size_gb, 1) })}
        </span>
      ),
      disabled: !!reason,
    };
  });
  // Models that are loaded come first inside their group: they answer now.
  const loaded = new Set(models.filter((m) => m.loaded).map((m) => m.id));
  return rows.sort(
    (a, b) => Number(loaded.has(b.id)) - Number(loaded.has(a.id)),
  );
}

export function pickerFilters(models: PickableModel[]): ModelSelectFilter[] {
  const loaded = new Set(models.filter((m) => m.loaded).map((m) => m.id));
  return [
    {
      key: "loaded",
      node: <span>{t("models.picker.filterLoaded")}</span>,
      match: (o) => loaded.has(o.id),
    },
    {
      key: "vision",
      node: (
        <span className="inline-flex items-center gap-1">
          <CapabilityIcon capability="vision" size={12} />
          {t("models.picker.filterVision")}
        </span>
      ),
      match: (o) => modalitiesOf(identityOf(o.id)).inputs.includes("image"),
    },
  ];
}

const pinnedModels = localStore<string[]>(
  "yunshu.console.models.pinned",
  [],
  (v): v is string[] =>
    Array.isArray(v) && v.every((x) => typeof x === "string"),
);
/** The models kept at the top of every list a model is chosen from. */
export function useModelPins() {
  return {
    pinned: useLocalStore(pinnedModels),
    onTogglePin: (id: string) =>
      pinnedModels.set((all) =>
        all.includes(id) ? all.filter((x) => x !== id) : [...all, id],
      ),
  };
}

export const pickerLabels = () => ({
  pinned: t("models.picker.pinned"),
  search: t("models.picker.search"),
  clearSearch: t("models.picker.clearSearch"),
  clearFilters: t("models.picker.clearFilters"),
  all: t("models.picker.all"),
  noResults: t("models.picker.noResults"),
  filters: t("playground.picker.filters"),
  pin: t("playground.picker.pin"),
  unpin: t("playground.picker.unpin"),
});
/** At the foot of the list: how many models it holds after the search and filters. */
export const countFooter = (count: number) =>
  t("playground.picker.count", { count });

/** Choose one model by name (id under it, icon, modalities); never a typed id. */
export function ModelPicker({
  models,
  value,
  onChange,
  className: asked,
  rules,
  label,
  align,
  unavailable,
  variant,
  size,
  disabled,
}: {
  models: PickableModel[];
  /** "ghost" is bare text, for a composer or a toolbar. */
  variant?: "field" | "ghost";
  size?: "sm" | "md";
  disabled?: boolean;
  value: string;
  onChange: (id: string) => void;
  /** Open the panel toward the left (a picker at the right edge of a clipped panel). */
  align?: "start" | "end";
  className?: string;
  rules?: PickerOptionRules;
  /** Accessible name of the control. */
  label?: string;
  /** Why nothing can be chosen right now (the engine is away on purpose): the picker is disabled and says it. */
  unavailable?: string;
}): ReactNode {
  useModelDirectory();
  const options = modelOptions(models, rules);
  const filters = useMemo(() => pickerFilters(models), [models]);
  const pins = useModelPins();
  // a field has one width; in a row of buttons (ghost) it is as wide as its words
  const className = asked ?? (variant === "ghost" ? "max-w-60" : "w-60");
  return (
    <div
      role="group"
      aria-label={label}
      aria-disabled={unavailable ? true : undefined}
      data-testid={unavailable ? "picker-unavailable" : undefined}
      className={`${className ?? ""}${unavailable ? " pointer-events-none opacity-60" : ""}`}
      {...(unavailable ? { inert: true } : {})}
    >
      <ModelSelect
        className="w-full"
        options={options}
        value={value}
        onChange={onChange}
        filters={filters}
        renderFooter={countFooter}
        {...pins}
        align={align}
        variant={variant}
        size={size}
        disabled={disabled}
        aria-label={label}
        labels={{
          placeholder: unavailable ?? t("models.picker.placeholder"),
          ...pickerLabels(),
        }}
      />
    </div>
  );
}

/** Choose several models; chips in the trigger, search, group select-all. */
export function ModelMultiPicker({
  models,
  value,
  onChange,
  className = "w-72",
  rules,
  label,
  max,
}: {
  models: PickableModel[];
  value: string[];
  onChange: (ids: string[]) => void;
  className?: string;
  rules?: PickerOptionRules;
  label?: string;
  max?: number;
}): ReactNode {
  useModelDirectory();
  const options = modelOptions(models, rules);
  const filters = useMemo(() => pickerFilters(models), [models]);
  return (
    <div role="group" aria-label={label} className={className}>
      <ModelMultiSelect
        className="w-full"
        options={options}
        value={value}
        onChange={onChange}
        filters={filters}
        max={max}
        labels={{
          placeholder: t("models.picker.placeholderMulti"),
          clear: t("models.picker.clear"),
          maxReached: max ? t("models.picker.maxReached", { max }) : undefined,
          selectedCount: (count) => t("models.picker.selectedCount", { count }),
          removeChip: (name) => t("models.picker.removeChip", { name }),
          moreCount: (count) => t("models.picker.moreCount", { count }),
          ...pickerLabels(),
        }}
      />
    </div>
  );
}
