import { useState } from "react";
import {
  Button,
  Card,
  CardContent,
  CardHeader,
  CardTitle,
  Field,
  Input,
  Progress,
  Textarea,
} from "@yuhuanowo/yunui";
import { MediaEmptyState, RankedList } from "@yuhuanowo/yunui/patterns";
import { ListOrdered } from "lucide-react";
import type { Connection } from "../api";
import { t } from "../i18n/index.ts";
import type { Engine } from "../ui";
import {
  ResultSlot,
  StudioLayout,
  StudioModelField,
  ensureLoaded,
  useChosenModel,
  useRun,
  useServing,
} from "./studio-parts";
import { cosine, parseRerank } from "./studio-lib";
import { postJson } from "./studio-net";

type Row = { index: number; score: number; text: string };

function Ranked({ rows, testId }: { rows: Row[]; testId: string }) {
  const top = rows.reduce((m, r) => Math.max(m, Math.abs(r.score)), 0) || 1;
  return (
    <div data-testid={testId}>
      <RankedList
        items={rows.map((r) => ({
          id: String(r.index),
          title: r.text,
          badges: (
            <Progress
              className="w-16 shrink-0"
              value={Math.max(0, (r.score / top) * 100)}
              label={r.text}
            />
          ),
          value: r.score.toFixed(3),
        }))}
      />
    </div>
  );
}

/** A small try-it pair: paste documents and a query, rank them by embedding similarity and by a reranker. */
export function SearchSection({
  connection,
  engine,
}: {
  connection: Connection;
  engine: Engine;
}) {
  const embedModels = useServing(connection, engine, "embed");
  const rerankModels = useServing(connection, engine, "rerank");
  const [embedModel, setEmbedModel] = useChosenModel(
    embedModels,
    connection.baseUrl,
    "embed",
  );
  const [rerankModel, setRerankModel] = useChosenModel(
    rerankModels,
    connection.baseUrl,
    "rerank",
  );
  const [query, setQuery] = useState("");
  const [docs, setDocs] = useState("");
  const [embedRows, setEmbedRows] = useState<Row[] | null>(null);
  const [dims, setDims] = useState<number | null>(null);
  const [rerankRows, setRerankRows] = useState<Row[] | null>(null);
  const embedRun = useRun();
  const rerankRun = useRun();
  const lines = docs
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  const ready = query.trim() !== "" && lines.length > 0;

  const embed = () =>
    embedRun.start(async (signal) => {
      await ensureLoaded(connection, embedModels, embedModel, signal);
      const r = await postJson<{ data: { embedding: number[] }[] }>(
        connection,
        "/embeddings",
        { json: { model: embedModel, input: [query, ...lines] } },
        signal,
      );
      const [q, ...d] = r.data.map((x) => x.embedding);
      setDims(q?.length ?? null);
      setEmbedRows(
        d
          .map((v, index) => ({
            index,
            score: cosine(q ?? [], v),
            text: lines[index],
          }))
          .sort((a, b) => b.score - a.score),
      );
    }, t("studio.search.failed"));

  const rerank = () =>
    rerankRun.start(async (signal) => {
      await ensureLoaded(connection, rerankModels, rerankModel, signal);
      const r = await postJson<unknown>(
        connection,
        "/rerank",
        { json: { model: rerankModel, query, documents: lines } },
        signal,
      );
      setRerankRows(parseRerank(r, lines));
    }, t("studio.search.failed"));

  const action = (
    <>
      <Button
        className="w-full"
        disabled={!ready || !rerankModel || rerankRun.busy}
        onClick={() => void rerank()}
        data-testid="search-rerank"
      >
        {t("studio.search.rerank")}
      </Button>
      <Button
        className="w-full"
        variant="outline"
        disabled={!ready || !embedModel || embedRun.busy}
        onClick={() => void embed()}
        data-testid="search-embed"
      >
        {t("studio.search.embed")}
      </Button>
    </>
  );
  const controls = (
    <>
      <Field label={t("studio.search.query")}>
        <Input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={t("studio.search.queryPlaceholder")}
          data-testid="search-query"
        />
      </Field>
      <Field
        label={t("studio.search.docs", { n: lines.length })}
        hint={t("studio.search.docsHint")}
      >
        <Textarea
          autoGrow
          maxRows={16}
          rows={4}
          value={docs}
          onChange={(e) => setDocs(e.target.value)}
          data-testid="search-docs"
        />
      </Field>
      <StudioModelField
        models={embedModels}
        value={embedModel}
        onChange={setEmbedModel}
        label={t("studio.search.embedModel")}
      />
      <StudioModelField
        models={rerankModels}
        value={rerankModel}
        onChange={setRerankModel}
        label={t("studio.search.rerankModel")}
      />
    </>
  );

  return (
    <StudioLayout
      controls={controls}
      action={action}
      empty={
        [embedRun, rerankRun].every(
          (r) => !r.busy && !r.error && !r.cancelled,
        ) &&
        !embedRows &&
        !rerankRows
      }
    >
      <div className="grid gap-4 @min-[80rem]/studio:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>{t("studio.search.embedTitle")}</CardTitle>
          </CardHeader>
          <CardContent>
            <ResultSlot
              testId="embed-result"
              minH="min-h-64"
              busy={embedRun.busy}
              filled={!!embedRows}
              onCancel={embedRun.cancel}
              onRetry={() => void embed()}
              error={embedRun.error}
              cancelled={embedRun.cancelled}
              status={t("studio.working")}
            >
              {embedRows ? (
                <div className="space-y-2">
                  {dims != null && (
                    <p className="m-0 text-xs text-muted-foreground">
                      {t("studio.search.dims", { n: dims })}
                    </p>
                  )}
                  <Ranked rows={embedRows} testId="embed-rows" />
                </div>
              ) : (
                !embedRun.busy &&
                !embedRun.error &&
                !embedRun.cancelled && (
                  <MediaEmptyState
                    icon={ListOrdered}
                    title={t("studio.search.emptyTitle")}
                    description={t("studio.search.empty")}
                  />
                )
              )}
            </ResultSlot>
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>{t("studio.search.rerankTitle")}</CardTitle>
          </CardHeader>
          <CardContent>
            <ResultSlot
              testId="rerank-result"
              minH="min-h-64"
              busy={rerankRun.busy}
              filled={!!rerankRows}
              onCancel={rerankRun.cancel}
              onRetry={() => void rerank()}
              error={rerankRun.error}
              cancelled={rerankRun.cancelled}
              status={t("studio.working")}
            >
              {rerankRows ? (
                <Ranked rows={rerankRows} testId="rerank-rows" />
              ) : (
                !rerankRun.busy &&
                !rerankRun.error &&
                !rerankRun.cancelled && (
                  <MediaEmptyState
                    icon={ListOrdered}
                    title={t("studio.search.emptyTitle")}
                    description={t("studio.search.empty")}
                  />
                )
              )}
            </ResultSlot>
          </CardContent>
        </Card>
      </div>
    </StudioLayout>
  );
}
