import { DocLink } from "./docs/DocLink";
import { useEffect, useMemo, useState } from "react";
import { copyLabels } from "./copy-labels.ts";
import { PageTitle } from "./settings/shared";
import { CopyField } from "@yuhuanowo/yunui";
import { CodeBlock } from "./LazyCodeBlock";
import {
  DashboardPage,
  GroupLabel,
  SettingRow,
  SettingsGroup,
} from "@yuhuanowo/yunui/patterns";
import { requestJson, type Connection } from "./api";
import { ApiCatalog } from "./ApiCatalog";
import { t, useLocale } from "./i18n/index.ts";
import {
  LAUNCH_COMMAND,
  TOKEN_ENV,
  buildIntegrations,
  engineRoot,
} from "./integrations";
import { ModelPicker } from "./LazyModelPicker";
import { supportsChat, type Engine } from "./ui";

export function ApiView({
  connection,
  engine,
}: {
  connection: Connection;
  engine: Engine;
}) {
  // the console process says which engine it fronts; without one the address in use is the engine's
  const [engineUrl, setEngineUrl] = useState<string | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    requestJson<{ engine_url?: unknown }>(connection, "/yunshu/console", {
      signal: controller.signal,
    }).then(
      (body) =>
        setEngineUrl(
          typeof body.engine_url === "string" ? body.engine_url : null,
        ),
      () => setEngineUrl(null),
    );
    return () => controller.abort();
  }, [connection]);
  const root = engineRoot(connection.baseUrl, engineUrl),
    [models, setModels] = useState<string[]>([]),
    [model, setModel] = useState("");
  const status = engine.status;
  useEffect(() => {
    if (!status) return;
    // only a model that can hold a chat goes into a client's setup: not a speech or image one
    const chat = status.models.filter(supportsChat);
    const ids = chat.map((item) => item.id);
    setModels(ids);
    setModel(
      (current) =>
        (ids.includes(current) ? current : undefined) ??
        chat.find((item) => item.loaded)?.id ??
        ids[0] ??
        "",
    );
  }, [status]);
  const [card, setCard] = useState<{
    id: string;
    max_input_tokens?: number;
    context_length?: number;
    max_tokens?: number;
    yunshu?: { max_output_tokens?: number; context?: { length?: number } };
  } | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    setCard(null);
    requestJson<{ data: NonNullable<typeof card>[] }>(connection, "/models", {
      signal: controller.signal,
    }).then(
      (body) => setCard(body.data.find((item) => item.id === model) ?? null),
      () => setCard(null),
    );
    return () => controller.abort();
  }, [connection, model]);
  const locale = useLocale();
  // The descriptions are translated inside buildIntegrations, so the language is a dependency.
  const context =
    card?.max_input_tokens ??
    card?.context_length ??
    card?.yunshu?.context?.length ??
    status?.models.find((m) => m.id === model)?.context_length;
  const output = card?.max_tokens ?? card?.yunshu?.max_output_tokens;
  const integrations = useMemo(
    () => buildIntegrations(root, model, context, output),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [root, model, context, output, locale],
  );
  return (
    <DashboardPage data-testid="api">
      <PageTitle
        title={t("api.page.title")}
        description={t("api.page.description")}
      />
      <DocLink slug="api/overview" label={t("docs.link.api")} />
      <SettingsGroup
        title={t("api.address.title")}
        footer={t("api.address.description")}
      >
        {(
          [
            ["api.address.openai", `${root}/v1`],
            ["api.address.anthropic", root],
          ] as const
        ).map(([label, value]) => (
          <SettingRow
            key={label}
            title={t(label)}
            stack
            control={
              <div className="w-full min-w-0 @md:w-80">
                <CopyField value={value} labels={copyLabels()} />
              </div>
            }
          />
        ))}
        <SettingRow
          title={t("api.address.modelLabel")}
          control={
            <ModelPicker
              className="w-full @md:w-80"
              models={(status?.models ?? []).filter(supportsChat)}
              value={models.includes(model) ? model : ""}
              onChange={setModel}
              label={t("api.address.modelAria")}
              align="end"
            />
          }
        />
      </SettingsGroup>
      <GroupLabel as="h2" title={t("api.clients.title")} />
      <div className="grid gap-4" data-testid="integrations">
        {integrations.map((item) => (
          <div
            key={item.id}
            className="flex min-w-0 flex-col"
            data-testid={`integration-${item.id}`}
          >
            <SettingsGroup title={item.title}>
              <p className="m-0 pt-3 text-xs text-muted-foreground">
                {item.description}
              </p>
              <div className="py-3">
                {LAUNCH_COMMAND[item.id] && (
                  <div className="mb-3" data-testid={`launch-${item.id}`}>
                    <p className="m-0 mb-1.5 text-xs text-muted-foreground">
                      {t("api.launch.label")}
                    </p>
                    <CodeBlock language="bash">
                      {LAUNCH_COMMAND[item.id]}
                    </CodeBlock>
                  </div>
                )}
                <CodeBlock language={item.language} filename={item.filename}>
                  {item.code}
                </CodeBlock>
              </div>
            </SettingsGroup>
          </div>
        ))}
      </div>
      <p className="text-xs text-muted-foreground">
        {t("api.clients.note", { env: TOKEN_ENV, fallback: "local" })}{" "}
        {t("api.clients.tokenWhere", { env: TOKEN_ENV })}{" "}
        <a className="underline underline-offset-2" href="#/keys">
          {t("api.clients.keysLink")}
        </a>
      </p>
      <ApiCatalog connection={connection} />
    </DashboardPage>
  );
}
