import { t } from "./i18n/index.ts";

/** The support tier of a model card as text; a family tier names its family (the engine reports the name its architecture declares). */
export function tierText(
  tier: string,
  label: string,
  family?: string | null,
): string {
  switch (tier) {
    case "first_tier":
      return family
        ? t("models.profile.tier.first_tier_family", { family })
        : t("models.profile.tier.first_tier");
    case "tuned_family":
      return t("models.profile.tier.tuned_family", { family: family ?? "" });
    case "generic_text":
      return t("models.profile.tier.generic_text");
    case "generic_vision":
      return t("models.profile.tier.generic_vision");
    case "decisions":
      return t("models.profile.tier.decisions");
    case "other_modality":
      return t("models.profile.tier.other_modality");
    default:
      return label || tier;
  }
}
