import { useState, useSyncExternalStore } from "react";
import { useTheme } from "next-themes";
import {
  Button,
  ChoiceCard,
  PaletteSwatches,
  Segmented,
  Switch,
  YUNUI_PALETTES,
  YUNUI_THEME_PRESETS,
  type YunUIPalette,
  type YunUIThemePresetName,
} from "@yuhuanowo/yunui";
import {
  GroupLabel,
  SettingRow,
  SettingsGroup,
} from "@yuhuanowo/yunui/patterns";
import { LanguageSwitcher } from "@yuhuanowo/yunui/language";
import {
  LOCALES,
  LOCALE_NAMES,
  isLocale,
  setLocale,
  t,
  tr,
  useLocale,
} from "./i18n/index.ts";
import { getLook, setLook, subscribeLook, type Look } from "./look.ts";

const NEUTRALS = ["gray", "sand", "slate", "mint", "rose", "dusk"] as const;
const MODES = ["light", "dark", "system", "true-black"] as const;

/** Everything YunUI lets a person choose about how it looks. */
export default function Appearance() {
  const locale = useLocale();
  const [switching, setSwitching] = useState(false);
  const look = useSyncExternalStore(subscribeLook, getLook);
  const { theme, setTheme } = useTheme();
  const presets = (
    Object.keys(YUNUI_THEME_PRESETS) as YunUIThemePresetName[]
  ).sort((a, b) => Number(b === "mono") - Number(a === "mono"));
  // i18n-keys: work.look.palette.
  const names = Object.fromEntries(
    YUNUI_PALETTES.map((p) => [p, tr(`work.look.palette.${p}`)]),
  ) as Record<YunUIPalette, string>;
  const swatches = (
    label: string,
    value: YunUIPalette | null,
    pick: (value: YunUIPalette | null) => void,
    palettes?: readonly YunUIPalette[],
  ) => (
    <div className="flex flex-wrap items-center gap-2">
      <Button
        size="sm"
        variant={value ? "ghost" : "secondary"}
        aria-pressed={!value}
        onClick={() => pick(null)}
      >
        {t("work.look.default")}
      </Button>
      <PaletteSwatches
        label={label}
        size="sm"
        palettes={palettes}
        names={names}
        value={value ?? undefined}
        onChange={pick}
      />
    </div>
  );
  return (
    <div id="settings-appearance" className="space-y-7">
      <section>
        <GroupLabel title={t("work.look.presets")} />
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {presets.map((id) => {
            const p = YUNUI_THEME_PRESETS[id];
            return (
              <ChoiceCard
                key={id}
                selected={look.preset === id && !look.brand && !look.neutral}
                onClick={() =>
                  setLook({
                    preset: id,
                    colours:
                      id === "mono"
                        ? null
                        : {
                            brand: p.brand,
                            accent: p.accent,
                            neutral: p.neutral,
                          },
                    brand: null,
                    neutral: null,
                  })
                }
                title={
                  <span className="flex items-center gap-2">
                    <span aria-hidden className="flex shrink-0 gap-1">
                      {id === "mono" ? (
                        <span className="size-3.5 rounded-full bg-foreground" />
                      ) : (
                        [p.neutral, p.accent, p.brand].map((c, i) => (
                          <span
                            key={i}
                            className="size-3.5 rounded-full ring-1 ring-edge ring-inset"
                            // the preset's own colours are the content here
                            style={{
                              background: `var(--scheme-${c}-${i ? 600 : 1000})`,
                            }}
                          />
                        ))
                      )}
                    </span>
                    {/* i18n-keys: work.look.preset. */}
                    {tr(`work.look.preset.${id}`)}
                  </span>
                }
              />
            );
          })}
        </div>
      </section>
      <section>
        <GroupLabel title={t("work.look.mode")} />
        <Segmented
          aria-label={t("work.look.mode")}
          value={theme ?? "system"}
          options={MODES.map((m) => ({
            value: m as string,
            // i18n-keys: work.look.mode.
            label: tr(`work.look.mode.${m}`),
          }))}
          onChange={setTheme}
        />
      </section>
      <section>
        <GroupLabel title={t("work.look.accent")} />
        {swatches(t("work.look.accent"), look.brand, (brand) =>
          setLook({ brand }),
        )}
      </section>
      <section>
        <GroupLabel title={t("work.look.neutral")} />
        {swatches(
          t("work.look.neutral"),
          look.neutral,
          (neutral) => setLook({ neutral }),
          NEUTRALS,
        )}
      </section>
      <SettingsGroup title={t("providers.appearance.interface")}>
        <SettingRow
          title={t("work.look.motion")}
          description={t("work.look.motionHelp")}
          control={
            <Segmented
              aria-label={t("work.look.motion")}
              value={look.motion}
              options={(["full", "calm", "off"] as const).map((m) => ({
                value: m as Look["motion"],
                // i18n-keys: work.look.motion.
                label: tr(`work.look.motion.${m}`),
              }))}
              onChange={(motion) => setLook({ motion })}
            />
          }
        />
        <SettingRow
          title={t("work.look.density")}
          description={t("work.look.densityHelp")}
          control={
            <Segmented
              aria-label={t("work.look.density")}
              value={look.scale}
              options={(["normal", "compact"] as const).map((d) => ({
                value: d as Look["scale"],
                // i18n-keys: work.look.density.
                label: tr(`work.look.density.${d}`),
              }))}
              onChange={(scale) => setLook({ scale })}
            />
          }
        />
        <SettingRow
          title={t("work.look.stats")}
          description={t("work.look.statsHelp")}
          control={
            <Switch
              label={t("work.look.stats")}
              checked={look.stats}
              onCheckedChange={(stats) => setLook({ stats })}
            />
          }
        />
        <SettingRow
          title={t("settings.appearance.language")}
          description={t("settings.appearance.languageHelp")}
          control={
            <LanguageSwitcher
              variant="field"
              className="w-full @md:w-64"
              locales={LOCALES.map((value) => ({
                value,
                label: LOCALE_NAMES[value],
              }))}
              currentLocale={locale}
              label={t("common.language.label")}
              pending={switching}
              onChange={(next) => {
                if (!isLocale(next)) return;
                setSwitching(true);
                void setLocale(next).finally(() => setSwitching(false));
              }}
            />
          }
        />
      </SettingsGroup>
    </div>
  );
}
