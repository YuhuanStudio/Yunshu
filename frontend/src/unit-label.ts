import { has, tr } from "./i18n/index.ts";

/** The label of a unit; an id the console has no wording for shows as its own name. */
export const unitLabel = (id: string) =>
  has(`models.unit.${id}`) ? tr(`models.unit.${id}`) : id;
