import { cleanKey } from "./key-text.ts";
import { useState } from "react";
import { PageHead } from "./PageHead";
import { DocLink } from "./docs/DocLink";
import {
  Button,
  Input,
  Kbd,
  PasswordInput,
  StableHeight,
  Switch,
  ThemeToggle,
} from "@yuhuanowo/yunui";
import { Banner, SettingRow, DashboardPage } from "@yuhuanowo/yunui/patterns";
import { Keyboard, Link2, Palette, ShieldCheck } from "lucide-react";
import { t, useLocale } from "./i18n/index.ts";
import { LanguageSwitch } from "./LanguageSwitch";
import { ConfigView } from "./ConfigView";
import { SETTINGS_SECTIONS, type SettingsSection } from "./route";
import { CorsSection, NetworkSection, ServiceSection } from "./Service";
import { Suspense } from "react";
import { lazyPart } from "./lazy-page";
const SettingsBackup = lazyPart(() => import("./SettingsBackup"));
const McpSettings = lazyPart(() => import("./McpSettings"));
const SearchProviders = lazyPart(async () => ({
  default: (await import("./SearchProviders")).SearchProviders,
}));
import {
  forgetRememberedToken,
  isTokenRemembered,
  setRememberedToken,
} from "./token-store";
import { ModelLeaseSettings } from "./ModelLeaseSettings";
import { SectionCard, useMinWidth, type Engine } from "./ui";
import type { Perform } from "./Models";
import type { Connection } from "./api";
export function Settings({
  section: requested,
  connection,
  save,
  disabled,
  engine,
  perform,
}: {
  /** The section to show (`#/settings/<section>`); the first when absent or unknown. */
  section: string | null;
  connection: Connection;
  save: (next: Connection) => void;
  disabled: boolean;
  engine: Engine;
  perform: Perform;
}) {
  useLocale();
  const [url, setUrl] = useState(connection.baseUrl),
    [token, setToken] = useState(connection.token),
    [error, setError] = useState(""),
    [remember, setRemember] = useState(isTokenRemembered);
  function applyRemember(on: boolean) {
    setRemember(on);
    if (!on) forgetRememberedToken();
  }
  function submit() {
    try {
      const parsed = new URL(url.trim());
      if (
        !["http:", "https:"].includes(parsed.protocol) ||
        parsed.username ||
        parsed.password ||
        parsed.search ||
        parsed.hash
      )
        throw Error(t("settings.connection.invalid"));
      const baseUrl = url.trim().replace(/\/+$/, "");
      save({ baseUrl, token: cleanKey(token) });
      if (remember && token.trim()) {
        if (!setRememberedToken(baseUrl, cleanKey(token))) {
          setError(t("settings.connection.rememberFailed"));
          return;
        }
      } else if (!remember) forgetRememberedToken();
      setError("");
    } catch (e) {
      setError(
        e instanceof Error ? e.message : t("settings.connection.invalidShort"),
      );
    }
  }
  const section: SettingsSection = (
    SETTINGS_SECTIONS as readonly string[]
  ).includes(requested ?? "")
    ? (requested as SettingsSection)
    : "connection";
  const tablet = useMinWidth(640);
  const mac =
    typeof navigator !== "undefined" &&
    /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent);
  const shortcuts: [string, string][] = [
    [mac ? "⌘K" : "Ctrl K", t("settings.shortcuts.palette")],
    ["Enter", t("settings.shortcuts.send")],
    ["Esc", t("settings.shortcuts.close")],
  ];
  return (
    <DashboardPage data-testid="settings">
      <PageHead
        title={t("settings.title")}
        description={t("settings.description")}
      />
      <DocLink slug="guides/configuration" label={t("docs.link.settings")} />
      <StableHeight watch={section} className="min-w-0">
        <div className="space-y-6">
          {section === "connection" && (
            <SectionCard
              id="settings-connection"
              icon={Link2}
              title={t("settings.connection.title")}
              description={t("settings.connection.description")}
              className="scroll-mt-4"
              bodyClassName="px-4 pb-4"
            >
              <SettingRow
                divider={false}
                title={
                  <label htmlFor="base-url">
                    {t("settings.connection.url")}
                  </label>
                }
                description={t("settings.connection.urlHelp")}
                control={
                  <Input
                    id="base-url"
                    className="w-full font-mono sm:w-72"
                    value={url}
                    onChange={(e) => {
                      setUrl(e.target.value);
                      setToken("");
                    }}
                    placeholder="http://127.0.0.1:8000"
                  />
                }
              />
              <SettingRow
                divider={false}
                title={
                  <label htmlFor="access-token">
                    {t("settings.connection.token")}
                  </label>
                }
                description={t("settings.connection.tokenHelp")}
                control={
                  <PasswordInput
                    id="access-token"
                    className="w-full sm:w-72"
                    autoComplete="off"
                    value={token}
                    onChange={(e) => setToken(e.target.value)}
                    placeholder={t("settings.connection.tokenPlaceholder")}
                    labels={{
                      show: t("settings.connection.showToken"),
                      hide: t("settings.connection.hideToken"),
                    }}
                  />
                }
              />
              <SettingRow
                divider={false}
                title={t("settings.connection.remember")}
                description={t("settings.connection.rememberHelp")}
                control={
                  <Switch
                    label={t("settings.connection.remember")}
                    checked={remember}
                    onCheckedChange={applyRemember}
                  />
                }
              />
              {error && (
                <p role="alert" className="pt-2 text-sm text-error">
                  {error}
                </p>
              )}
              <div>
                <Button disabled={disabled} onClick={submit}>
                  {t("settings.connection.save")}
                </Button>
              </div>
            </SectionCard>
          )}
          {section === "connection" && (
            <Suspense fallback={null}>
              <SettingsBackup baseUrl={connection.baseUrl} />
            </Suspense>
          )}
          {section === "appearance" && (
            <SectionCard
              id="settings-appearance"
              icon={Palette}
              title={t("settings.appearance.title")}
              className="scroll-mt-4"
              bodyClassName="px-4"
            >
              <SettingRow
                divider={false}
                title={t("settings.appearance.dark")}
                description={t("settings.appearance.darkHelp")}
                control={
                  <span data-theme-toggle>
                    <ThemeToggle variant="pill" />
                  </span>
                }
              />
              <SettingRow
                divider={false}
                title={t("settings.appearance.language")}
                description={t("settings.appearance.languageHelp")}
                control={<LanguageSwitch variant="pill" />}
              />
            </SectionCard>
          )}
          {section === "models" && (
            <div id="settings-models" className="scroll-mt-4 space-y-6">
              <ModelLeaseSettings
                connection={connection}
                engine={engine}
                perform={perform}
                busy={disabled}
              />
              <Banner
                tone="neutral"
                icon={<ShieldCheck size={16} />}
                title={t("settings.permissions.title")}
                description={t("settings.permissions.description")}
              />
            </div>
          )}
          {section === "config" && (
            <div id="settings-config" className="scroll-mt-4">
              <ConfigView
                connection={connection}
                loadedModels={(engine.status?.models ?? [])
                  .filter((m) => m.loaded)
                  .map((m) => m.id)}
              />
            </div>
          )}
          {section === "service" && <ServiceSection connection={connection} />}
          {section === "network" && (
            <div id="settings-network" className="scroll-mt-4 space-y-6">
              <NetworkSection connection={connection} />
              <CorsSection connection={connection} />
              <Suspense fallback={null}>
                <SearchProviders connection={connection} />
              </Suspense>
            </div>
          )}
          {section === "mcp" && (
            <div id="settings-mcp" className="min-h-80 scroll-mt-4">
              <Suspense fallback={null}>
                <McpSettings connection={connection} />
              </Suspense>
            </div>
          )}
          {section === "shortcuts" && tablet ? (
            <SectionCard
              id="settings-shortcuts"
              icon={Keyboard}
              title={t("settings.shortcuts.title")}
              className="scroll-mt-4"
              bodyClassName="px-4 pb-3"
            >
              <ul
                className="divide-y divide-border"
                data-testid="shortcut-list"
              >
                {shortcuts.map(([keys, text]) => (
                  <li
                    key={keys}
                    className="flex items-center justify-between gap-4 py-2 text-sm"
                  >
                    <span className="min-w-0 truncate">{text}</span>
                    <Kbd>{keys}</Kbd>
                  </li>
                ))}
              </ul>
            </SectionCard>
          ) : null}
        </div>
      </StableHeight>
    </DashboardPage>
  );
}
