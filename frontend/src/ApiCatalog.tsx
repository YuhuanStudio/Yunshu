import { useEffect, useMemo, useState } from "react";
import { copyLabels } from "./copy-labels.ts";
import { Button, Badge, CopyButton, SearchInput } from "@yuhuanowo/yunui";
import { DataTable, GroupLabel } from "@yuhuanowo/yunui/patterns";
import { ExternalLink } from "lucide-react";
import { ApiError, type Connection } from "./api";
import { requestServerJson } from "./management-api";
import { t } from "./i18n/index.ts";
import { tableLabels } from "./data-table-labels";
import { SmallSelect } from "./ui";
type Operation = {
  method: string;
  path: string;
  summary: string;
  tag: string;
  id: string;
};
export function ApiCatalog({ connection }: { connection: Connection }) {
  const [operations, setOperations] = useState<Operation[]>([]),
    [error, setError] = useState<unknown>(null),
    [loading, setLoading] = useState(true),
    [attempt, setAttempt] = useState(0),
    [query, setQuery] = useState(""),
    [tag, setTag] = useState("all");
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    setOperations([]);
    void requestServerJson<{ paths?: Record<string, Record<string, unknown>> }>(
      connection,
      "/openapi.json",
      { signal: controller.signal },
    )
      .then((schema) => {
        if (controller.signal.aborted) return;
        const next: Operation[] = [];
        for (const [path, methods] of Object.entries(schema?.paths ?? {})) {
          for (const [method, value] of Object.entries(methods)) {
            if (
              !["get", "post", "put", "patch", "delete"].includes(method) ||
              !value ||
              typeof value !== "object"
            )
              continue;
            const item = value as Record<string, unknown>;
            next.push({
              method: method.toUpperCase(),
              path,
              summary: typeof item.summary === "string" ? item.summary : "",
              tag:
                Array.isArray(item.tags) && typeof item.tags[0] === "string"
                  ? item.tags[0]
                  : t("api.catalog.tag.other"),
              id: typeof item.operationId === "string" ? item.operationId : "",
            });
          }
        }
        setOperations(next);
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(e ?? new Error());
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, attempt]);
  const tags = useMemo(
    () => [...new Set(operations.map((item) => item.tag))].sort(),
    [operations],
  );
  const rows = operations.filter(
    (item) =>
      (tag === "all" || item.tag === tag) &&
      `${item.method} ${item.path} ${item.summary}`
        .toLowerCase()
        .includes(query.toLowerCase()),
  );
  const root = connection.baseUrl.replace(/\/+$/, "").replace(/\/v1$/, "");
  return (
    <div className="min-w-0 space-y-2" data-testid="api-catalog">
      <GroupLabel
        as="h2"
        title={t("api.catalog.title")}
        description={t("api.catalog.description", { count: operations.length })}
        action={
          <Button
            size="sm"
            variant="secondary"
            onClick={() =>
              window.open(root + "/docs", "_blank", "noopener,noreferrer")
            }
          >
            <ExternalLink size={13} />
            {t("api.catalog.docs")}
          </Button>
        }
      />
      <div className="flex flex-wrap gap-3">
        <SearchInput
          size="sm"
          className="sm:max-w-sm"
          aria-label={t("api.catalog.search.aria")}
          placeholder={t("api.catalog.search.placeholder")}
          value={query}
          onChange={setQuery}
        />
        <SmallSelect
          className="w-48"
          aria-label={t("api.catalog.tag.aria")}
          value={tag}
          onChange={setTag}
          options={[
            { value: "all", label: t("api.catalog.tag.all") },
            ...tags.map((item) => ({ value: item, label: item })),
          ]}
        />
      </div>
      <DataTable
        label={t("api.catalog.table.aria")}
        labels={{
          ...tableLabels(),
          empty: t("api.catalog.empty"),
          emptyDescription: t("api.catalog.emptyNote"),
          noResults: t("api.catalog.empty"),
          noResultsDescription: t("api.catalog.emptyNote"),
          loading: t("api.catalog.loading"),
        }}
        columnMenu={false}
        loading={loading}
        error={
          error == null ? undefined : (
            <>
              <span className="block">
                {error instanceof ApiError
                  ? error.publicMessage
                  : t("api.catalog.error")}
              </span>
              <span className="block">{t("api.catalog.unavailable")}</span>
            </>
          )
        }
        onRetry={() => setAttempt((n) => n + 1)}
        maxHeight={512}
        filtered={query !== "" || tag !== "all"}
        rows={rows}
        rowId={(item) => item.method + item.path}
        columns={[
          {
            id: "method",
            header: t("api.catalog.table.method"),
            width: "content",
            align: "center",
            sortable: true,
            sortValue: (item) => item.method,
            cell: (item) => (
              <Badge
                variant={item.method === "GET" ? "secondary" : "info"}
                className="font-mono"
              >
                {item.method}
              </Badge>
            ),
          },
          {
            id: "path",
            header: t("api.catalog.table.path"),
            sortable: true,
            resizable: false,
            minWidth: 160,
            cell: (item) => (
              <span className="flex min-w-0 items-center gap-1">
                <a
                  className="truncate font-mono text-xs underline underline-offset-4"
                  title={item.path}
                  href={`${root}/docs#/${encodeURIComponent(item.tag)}/${encodeURIComponent(item.id)}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  {item.path}
                </a>
                <CopyButton
                  iconOnly
                  value={root + item.path}
                  labels={copyLabels(
                    t("api.catalog.copy", {
                      method: item.method,
                      path: item.path,
                    }),
                  )}
                />
              </span>
            ),
          },
          {
            id: "summary",
            header: t("api.catalog.table.function"),
            hideBelow: 720,
            cell: (item) => (
              <span
                className="block truncate text-xs text-muted-foreground"
                title={item.summary}
              >
                {item.summary}
              </span>
            ),
          },
        ]}
      />
    </div>
  );
}
