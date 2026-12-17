import { LiveNumber as YunUILiveNumber } from "@yuhuanowo/yunui";
import { fixed, number } from "./i18n/format.ts";
import { useLocale } from "./i18n/index.ts";

/** YunUI's LiveNumber with the console's number format (its locale) mapped in. */
export function LiveNumber({
  value,
  digits = 0,
  jumpKey,
  format,
  className,
}: {
  value: number | null;
  digits?: number;
  jumpKey?: string | number | null;
  format?: (v: number) => string;
  className?: string;
}) {
  const locale = useLocale();
  return (
    <YunUILiveNumber
      value={value}
      jumpKey={jumpKey}
      className={className}
      locale={locale}
      format={
        format ?? ((v) => (digits > 0 ? fixed(v, digits) : number(v, 0)))
      }
    />
  );
}
