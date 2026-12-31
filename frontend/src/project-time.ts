import { t, type Locale } from "./i18n/index.ts";

/** "Just now", "3 minutes ago", and after a month the date. */
export function ago(at: number, locale: Locale) {
  const s = (at - Date.now()) / 1000;
  if (s > -60) return t("projects.now");
  const format = new Intl.RelativeTimeFormat(locale, { numeric: "auto" });
  if (s > -3600) return format.format(Math.round(s / 60), "minute");
  if (s > -86400) return format.format(Math.round(s / 3600), "hour");
  if (s > -86400 * 30) return format.format(Math.round(s / 86400), "day");
  return new Date(at).toLocaleDateString(locale, {
    month: "short",
    day: "numeric",
  });
}
