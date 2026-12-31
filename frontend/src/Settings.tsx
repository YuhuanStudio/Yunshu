import { shortcutGroups } from "./shortcut-list";
import { DocLink } from "./docs/DocLink";
import { cleanKey } from "./key-text.ts";
import { useState } from "react";
import {
  Alert,
  Button,
  Input,
  Kbd,
  PasswordInput,
  StableHeight,
  Switch,
} from "@yuhuanowo/yunui";
import {
  SettingRow,
  SettingsGroup,
  DashboardPage,
} from "@yuhuanowo/yunui/patterns";
import { ShieldCheck } from "lucide-react";
import {
  loadWorkMessages,
  t,
  useLocale,
  loadPlaygroundMessages,
  loadStudioMessages,
  loadModelMessages,
} from "./i18n/index.ts";
import { ConfigView } from "./ConfigView";
import { SETTINGS_SECTIONS, type SettingsSection } from "./route";
import { CorsSection, NetworkSection, ServiceSection } from "./Service";
import { Suspense } from "react";
import { lazyPart } from "./lazy-page";
const SettingsBackup = lazyPart(() => import("./SettingsBackup"));
const withWork = async <T,>(part: Promise<T>) => {
  const [module] = await Promise.all([part, loadWorkMessages("providers")]);
  return module;
};
const McpSettings = lazyPart(() => withWork(import("./McpSettings")));
const Appearance = lazyPart(() => withWork(import("./Appearance")));
const SettingsGeneral = lazyPart(() => withWork(import("./SettingsGeneral")));
const SettingsPlanned = lazyPart(async () => {
  const [module] = await Promise.all([
    import("./SettingsPlanned"),
    loadWorkMessages("providers", "mcp"),
  ]);
  return module;
});
const Defaults = lazyPart(async () => {
  const [module] = await Promise.all([
    import("./settings/Defaults"),
    loadWorkMessages("providers", "defaults"),
    loadPlaygroundMessages(),
    loadStudioMessages(),
  ]);
  return module;
});
const Live = lazyPart(async () => {
  const [module] = await Promise.all([
    import("./settings/LiveTalk"),
    loadStudioMessages(),
    loadPlaygroundMessages(),
    loadModelMessages(),
  ]);
  return module;
});
const SearchProviders = lazyPart(async () => ({
  default: (await import("./SearchProviders")).SearchProviders,
}));
import {
  forgetRememberedToken,
  isTokenRemembered,
  setRememberedToken,
} from "./token-store";
import { SettingsEngine } from "./settings/live";
import { ModelLeaseSettings } from "./ModelLeaseSettings";
import { type Engine } from "./ui";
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
    : "general";
  return (
    <DashboardPage data-testid="settings">
      <h1 className="sr-only">{t("settings.title")}</h1>
      {section === "config" && (
        <DocLink slug="guides/configuration" label={t("docs.link.settings")} />
      )}
      <StableHeight watch={section} className="min-w-0">
        <div className="space-y-6">
          {section === "connection" && (
            <div id="settings-connection" className="scroll-mt-4">
              <SettingsGroup
                title={t("settings.connection.title")}
                footer={t("settings.connection.description")}
              >
                <SettingRow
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
                {error && <Alert variant="error">{error}</Alert>}
                <div className="py-3">
                  <Button size="sm" disabled={disabled} onClick={submit}>
                    {t("settings.connection.save")}
                  </Button>
                </div>
              </SettingsGroup>
            </div>
          )}
          {section === "connection" && (
            <Suspense fallback={null}>
              <SettingsBackup baseUrl={connection.baseUrl} />
            </Suspense>
          )}
          {section === "appearance" && (
            <Suspense fallback={null}>
              <Appearance />
            </Suspense>
          )}
          {(section === "defaults" || section === "live") && (
            <Suspense fallback={null}>
              {section === "defaults" ? (
                <Defaults connection={connection} engine={engine} />
              ) : (
                <Live connection={connection} engine={engine} />
              )}
            </Suspense>
          )}
          <SettingsEngine.Provider value={{ connection, engine }}>
            {(section === "general" ||
              section === "features" ||
              section === "about") && (
              <Suspense fallback={null}>
                <SettingsGeneral
                  section={section}
                  version={engine.status?.version ?? null}
                />
              </Suspense>
            )}
          </SettingsEngine.Provider>
          {section === "models" && (
            <div id="settings-models" className="scroll-mt-4 space-y-6">
              <ModelLeaseSettings
                connection={connection}
                engine={engine}
                perform={perform}
                busy={disabled}
              />
              <Alert
                variant="neutral"
                icon={<ShieldCheck size={16} />}
                title={t("settings.permissions.title")}
              >
                {t("settings.permissions.description")}
              </Alert>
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
          <SettingsEngine.Provider value={{ connection, engine }}>
            {(section === "connectors" || section === "skills") && (
              <Suspense fallback={null}>
                <SettingsPlanned section={section} />
              </Suspense>
            )}
          </SettingsEngine.Provider>
          {section === "shortcuts" ? (
            <div id="settings-shortcuts" className="scroll-mt-4">
              <div data-testid="shortcut-list" className="space-y-8">
                {shortcutGroups().map((group) => (
                  <SettingsGroup key={group.title} title={group.title}>
                    {group.items.map(({ label, keys }) => (
                      <SettingRow
                        key={label}
                        title={label}
                        stack={false}
                        control={
                          <span className="flex gap-1">
                            {keys.map((key) => (
                              <Kbd key={key}>{key}</Kbd>
                            ))}
                          </span>
                        }
                      />
                    ))}
                  </SettingsGroup>
                ))}
              </div>
            </div>
          ) : null}
        </div>
      </StableHeight>
    </DashboardPage>
  );
}
