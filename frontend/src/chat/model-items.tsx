import type { ChatComposerModel } from "@yuhuanowo/yunui/chat";
import type { ModelSelectOption } from "@yuhuanowo/yunui/pickers";
import { t } from "../i18n/index.ts";
import { LocalModelIcon, modelLabel, number, supportsChat } from "../ui";
import type { Model } from "../ui";
import { twinIds as twinsOf, variantOf } from "./model-variant.ts";

type Row = Pick<Model, "id" | "kind"> &
  Partial<Pick<Model, "loaded" | "loading" | "size_gb">>;

/** One model as a menu row: icon + display name, under "Loaded" or "Available to load", and at most one short
 *  line: its size when it has to be loaded first, "Loading…" while it loads. Only chat models are offered. */

function rowOf(m: Row, loadingIds: ReadonlySet<string>, twin = false) {
  const loading = !!m.loading || loadingIds.has(m.id);
  const loaded = !!m.loaded && !loading;
  const size = loading
    ? t("playground.model.loadingShort")
    : !loaded && m.size_gb != null
      ? t("models.picker.sizeGb", { gb: number(m.size_gb, 1) })
      : undefined;
  const description =
    [twin ? variantOf(m.id) : undefined, size].filter(Boolean).join(" · ") ||
    undefined;
  return {
    id: m.id,
    label: modelLabel(m.id),
    description,
    icon: <LocalModelIcon id={m.id} size={16} />,
    group: loaded ? "loaded" : "loadable",
    groupLabel: loaded
      ? t("playground.model.groupLoaded")
      : t("playground.model.groupLoadable"),
  };
}

const chatRows = (models: readonly Row[]) =>
  models
    .filter((m) => supportsChat(m))
    .map((m) => ({ m }))
    .sort(
      (a, b) =>
        Number(!!b.m.loaded && !b.m.loading) -
        Number(!!a.m.loaded && !a.m.loading),
    )
    .map((x) => x.m);

/** Rows for ChatComposer's own model menu (`modelItems`). */
export function composerModelItems(
  models: readonly Row[],
  loadingIds: ReadonlySet<string>,
): ChatComposerModel[] {
  const rows = chatRows(models);
  const twins = twinsOf(
    rows.map((m) => ({ id: m.id, label: modelLabel(m.id) })),
  );
  return rows.map((m) => rowOf(m, loadingIds, twins.has(m.id)));
}

/** The same rows for YunUI's ModelSelect (the compare columns). */
export function selectModelOptions(
  models: readonly Row[],
  loadingIds: ReadonlySet<string>,
): ModelSelectOption[] {
  const rows = chatRows(models);
  const twins = twinsOf(
    rows.map((m) => ({ id: m.id, label: modelLabel(m.id) })),
  );
  return rows.map((m) => {
    const r = rowOf(m, loadingIds, twins.has(m.id));
    return {
      id: r.id,
      label: r.label,
      group: r.group,
      groupLabel: r.groupLabel,
      searchText: m.id,
      icon: r.icon,
      detail: r.description,
    };
  });
}
