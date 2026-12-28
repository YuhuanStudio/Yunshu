import { useEffect, useMemo, useState } from "react";
import { copyLabels } from "./copy-labels.ts";
import { PageHead } from "./PageHead";
import { DocLink } from "./docs/DocLink";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  Field,
  CopyField,
} from "@yuhuanowo/yunui";
import { CodeBlock } from "./LazyCodeBlock";
import { DashboardPage, SectionRow } from "@yuhuanowo/yunui/patterns";
import {
  Bot,
  Code2,
  Globe,
  KeyRound,
  Terminal,
  type LucideIcon,
} from "lucide-react";
import { requestJson, type Connection } from "./api";
import { ApiCatalog } from "./ApiCatalog";
import { t, useLocale } from "./i18n/index.ts";
import {
  LAUNCH_COMMAND,
  TOKEN_ENV,
  buildIntegrations,
  engineRoot,
} from "./integrations";
import { SectionCard, modelLabel, supportsChat, type Engine } from "./ui";

const integrationIcon: Record<string, LucideIcon> = {
  "claude-code": Bot,
  codex: Bot,
  opencode: Bot,
  openai: Code2,
  anthropic: Code2,
  curl: Terminal,
};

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
      <PageHead
        title={t("api.page.title")}
        description={t("api.page.description")}
      />
      <DocLink slug="api/overview" label={t("docs.link.api")} />
      <SectionCard
        icon={Globe}
        title={t("api.address.title")}
        description={t("api.address.description")}
      >
        <div className="grid gap-5 lg:grid-cols-2 lg:items-end 2xl:grid-cols-[1fr_1fr_auto]">
          <Field label={t("api.address.openai")}>
            <CopyField value={`${root}/v1`} labels={copyLabels()} />
          </Field>
          <Field label={t("api.address.anthropic")}>
            <CopyField value={root} labels={copyLabels()} />
          </Field>
          <Field label={t("api.address.modelLabel")} className="min-w-0">
            <div>
              <Select
                value={model || undefined}
                onValueChange={setModel}
                disabled={!models.length}
              >
                <SelectTrigger
                  aria-label={t("api.address.modelAria")}
                  className="w-full lg:w-56"
                >
                  <SelectValue placeholder="local" />
                </SelectTrigger>
                <SelectContent>
                  {models.map((id) => (
                    <SelectItem key={id} value={id}>
                      {modelLabel(id)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </Field>
        </div>
      </SectionCard>
      <SectionRow title={t("api.clients.title")} />
      <div className="grid gap-4 lg:grid-cols-2" data-testid="integrations">
        {integrations.map((item) => (
          <SectionCard
            key={item.id}
            icon={integrationIcon[item.id] ?? KeyRound}
            title={item.title}
            description={item.description}
            className="min-w-0"
            data-testid={`integration-${item.id}`}
          >
            {LAUNCH_COMMAND[item.id] && (
              <div className="mb-3" data-testid={`launch-${item.id}`}>
                <p className="mb-1.5 text-xs text-muted-foreground">
                  {t("api.launch.label")}
                </p>
                <CodeBlock language="bash">{LAUNCH_COMMAND[item.id]}</CodeBlock>
              </div>
            )}
            <CodeBlock language={item.language} filename={item.filename}>
              {item.code}
            </CodeBlock>
          </SectionCard>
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
