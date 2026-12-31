import { has, t, tr } from "./i18n/index.ts";
import type { Profile } from "./model-profile.ts";
import { tierText } from "./model-tier.ts";

export interface Chip {
  key: string;
  label: string;
  why: string;
}

/** A serving layer's human name (the engine reports an id such as flash_next); an id with no name shows as itself. */
export function layerLabel(layer: string): string {
  const key = `models.detail.layer.${layer}`;
  // i18n-keys: models.detail.layer.
  return has(key) ? tr(key) : layer;
}

/** A drafter's human name (the engine reports mtp / dflash); an unknown kind shows as itself. */
export function drafterKindLabel(kind: string): string {
  const key = `models.detail.drafterKind.${kind}`;
  // i18n-keys: models.detail.drafterKind.
  return has(key) ? tr(key) : kind;
}

/** What the engine runs (loaded) or would run (not loaded) for this checkpoint, from the model card's own blocks. */
export function engineChips(p: Profile | null, loaded: boolean): Chip[] {
  if (!p) return [];
  const chips: Chip[] = [];
  const s = loaded ? p.serving : null;
  if (s?.layer)
    chips.push({
      key: "layer",
      label: layerLabel(s.layer),
      why: t("models.detail.caps.why.layer"),
    });
  if (s?.drafter?.inUse)
    chips.push({
      key: "drafter",
      label: t("models.detail.facts.drafter", {
        kind: drafterKindLabel(s.drafter.kind ?? ""),
      }),
      why: p.drafter?.reason ?? t("models.detail.caps.why.drafter"),
    });
  else if (!loaded && p.drafter && p.drafter.kind !== "none")
    chips.push({
      key: "drafter",
      label: t("models.detail.facts.drafter", {
        kind: drafterKindLabel(p.drafter.kind),
      }),
      why: p.drafter.reason ?? t("models.detail.caps.why.drafterPlan"),
    });
  if (p.prefixCache?.supported)
    chips.push({
      key: "prefix",
      label: t("models.detail.facts.prefix"),
      why: p.prefixCache.reason ?? t("models.detail.caps.why.prefix"),
    });
  if (s?.expertStreaming?.active)
    chips.push({
      key: "streaming",
      label: t("models.detail.facts.streaming"),
      why: t("models.detail.caps.why.streaming"),
    });
  if (p.support?.label)
    chips.push({
      key: "tier",
      label: tierText(p.support.tier, p.support.label, p.support.family),
      why: t("models.detail.caps.why.tier"),
    });
  return chips;
}
