import { AdminKeyButton } from "./AdminKeyButton";
import { isEmptyValue, pairText } from "./pair-text.ts";
import { useEffect, useState, type ReactNode } from "react";
import { PageHead } from "./PageHead";
import { useRouteAction } from "./useRouteAction";
import { Details } from "./Details";
import { downloadFailure } from "./load-failure.ts";
import { t } from "./i18n/index.ts";
import {
  Alert,
  Badge,
  Button,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  Card,
  IconButton,
  Input,
  Popover,
  PopoverContent,
  PopoverTrigger,
  Progress,
  Field,
  StateMessage,
} from "@yuhuanowo/yunui";
import { ModelEntity } from "@yuhuanowo/yunui/model";
import {
  DashboardPage,
  DataTable,
  type DataTableColumn,
} from "@yuhuanowo/yunui/patterns";
import {
  ArrowUpRight,
  ArrowUpToLine,
  Download,
  Info,
  Pause,
  Play,
  RotateCcw,
  X,
} from "lucide-react";
import { ApiError, type Connection } from "./api";
import {
  cancelDownload,
  downloadFirst,
  pauseDownload,
  resumeDownload,
  diskShortfall,
  isActive,
  parsePatterns,
  REPO_RE,
  startDownload,
  type DownloadJob,
  type DownloadRequest,
} from "./admin-models-api";
import { useDownloads } from "./admin-hooks";
import { tableLabels } from "./data-table-labels";
import { useMinWidth } from "./ui";
import { bytesText, rateText } from "./byte-format";
import { detailText } from "./errors";
import { ByteValue } from "./ByteValue";
import { HubSearch } from "./HubSearch";
import { FitLines, useRepoFit } from "./DownloadFit";
import { Reasoned } from "./Reasoned";
import { StatusDot, type StatusTone } from "./StatusDot";
import {
  elapsed,
  fixed,
  LocalModelIcon,
  SectionCard,
  UnavailableNotice,
  type Engine,
} from "./ui";

const jobTone = (j: DownloadJob): StatusTone =>
  j.state === "failed"
    ? "failed"
    : j.state === "paused"
      ? "queued"
      : j.state === "running" || j.state === "queued"
        ? "running"
        : j.state === "done"
          ? "done"
          : "cancelled";

const jobLabel = (j: DownloadJob) =>
  j.state === "queued"
    ? j.queuePosition != null
      ? t("downloads.state.queuedAt", { n: j.queuePosition + 1 })
      : t("downloads.state.queued")
    : j.state === "running"
      ? t("downloads.state.running")
      : j.state === "paused"
        ? t("downloads.state.paused")
        : j.state === "done"
          ? t("downloads.state.done")
          : j.state === "cancelled"
            ? t("downloads.state.cancelled")
            : t("downloads.state.failed");

export function percentDone(j: DownloadJob): number | null {
  return j.bytesTotal && j.bytesTotal > 0 && j.bytesDone != null
    ? Math.max(0, Math.min(100, (j.bytesDone / j.bytesTotal) * 100))
    : null;
}

/** One icon action of a row, named for the repository it acts on. */
function RowAction({
  label,
  repo,
  busy,
  onClick,
  children,
}: {
  label: string;
  repo: string;
  busy: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <IconButton
      size="sm"
      disabled={busy}
      label={`${label} ${repo}`}
      title={label}
      tooltip={false}
      icon={children}
      onClick={onClick}
    />
  );
}

/** The download jobs as YunUI DataTable columns: each figure column as wide as its widest value. */
function jobColumns({
  wide,
  busy,
  onCancel,
  onResume,
  onPause,
  onFirst,
}: {
  wide: boolean;
  busy: boolean;
  onCancel: (j: DownloadJob) => void;
  onResume: (j: DownloadJob) => void;
  onPause: (j: DownloadJob) => void;
  onFirst: (j: DownloadJob) => void;
}): DataTableColumn<DownloadJob>[] {
  return [
    {
      id: "repo",
      header: t("downloads.col.repo"),
      resizable: false,
      minWidth: 72,
      card: "title",
      cell: (job) => (
        <span title={job.repo}>
          <ModelEntity
            layout={wide ? "inline" : "stacked"}
            icon={<LocalModelIcon id={job.repo} size={20} />}
            name={
              // a phone has no room for the owner: without it the rows stay tellable apart
              <>
                <span className="hidden sm:inline">
                  {job.repo.slice(0, job.repo.indexOf("/") + 1)}
                </span>
                {job.repo.slice(job.repo.indexOf("/") + 1)}
              </>
            }
            badges={
              job.revision ? (
                <Badge variant="secondary">{job.revision}</Badge>
              ) : undefined
            }
            id={job.patterns.length > 0 ? job.patterns.join(", ") : undefined}
          />
        </span>
      ),
    },
    {
      id: "state",
      header: t("downloads.col.state"),
      card: "aside",
      width: "content",
      align: "center",
      cell: (job) => <JobState job={job} />,
    },
    {
      id: "progress",
      header: t("downloads.col.progress"),
      card: "line",
      width: "content",
      align: "right",
      cell: (job) => {
        const pct = percentDone(job),
          active = isActive(job),
          paused = job.state === "paused";
        return (
          <div data-testid="download-stats">
            {active || paused || job.state === "done" ? (
              <div
                className={
                  wide
                    ? "relative ml-auto w-fit min-w-28"
                    : "flex w-full flex-col gap-1"
                }
              >
                <div>
                  {isEmptyValue(job.bytesDone) &&
                  isEmptyValue(job.bytesTotal) ? (
                    // nothing known yet: one dash, not "— / —"
                    <span className="text-muted-foreground">—</span>
                  ) : (
                    <>
                      <ByteValue bytes={job.bytesDone} />
                      <span className="text-xs text-muted-foreground">
                        {" / "}
                        <ByteValue bytes={job.bytesTotal} />
                      </span>
                    </>
                  )}
                </div>
                {pct != null ? (
                  <Progress
                    className={
                      wide ? "absolute left-0 right-0 top-full mt-1" : "w-full"
                    }
                    value={pct}
                    label={t("downloads.progressAria", { repo: job.repo })}
                  />
                ) : (
                  active && (
                    <Progress
                      className={
                        wide
                          ? "absolute left-0 right-0 top-full mt-1"
                          : "w-full"
                      }
                      indeterminate
                      label={t("downloads.progressAria", { repo: job.repo })}
                    />
                  )
                )}
              </div>
            ) : (
              <span className="text-muted-foreground">—</span>
            )}
          </div>
        );
      },
    },
    {
      id: "speed",
      header: t("downloads.col.speed"),
      card: "meta",
      width: "content",
      align: "right",
      hideBelow: 640,
      cell: (job) => {
        const active = isActive(job);
        return (
          <span title={t("downloads.rateTitle")}>
            {active && job.state !== "queued" ? (
              <span>
                {rateText(job.rateBps)}
                <span className="ml-1.5 text-xs text-muted-foreground">
                  {t("downloads.eta", {
                    time: job.etaS == null ? "—" : elapsed(job.etaS),
                  })}
                </span>
              </span>
            ) : (
              <span className="text-muted-foreground">—</span>
            )}
          </span>
        );
      },
    },
    {
      id: "files",
      header: t("downloads.col.files"),
      card: "meta",
      width: "content",
      align: "right",
      hideBelow: 800,
      cell: (job) => (
        <span className="text-muted-foreground">
          {job.filesTotal != null && job.filesTotal > 0
            ? pairText(job.filesDone ?? 0, job.filesTotal)
            : "—"}
        </span>
      ),
    },
    {
      id: "actions",
      header: <span className="sr-only">{t("downloads.col.actions")}</span>,
      label: t("downloads.col.actions"),
      card: "line",
      width: "content",
      align: "right",
      cell: (job) => {
        const active = isActive(job),
          paused = job.state === "paused",
          resumable = job.state === "cancelled" || job.state === "failed";
        return (
          <>
            {active || paused ? (
              <div className="flex justify-end gap-0.5">
                {job.state === "queued" && (job.queuePosition ?? 0) > 0 && (
                  <RowAction
                    label={t("downloads.first")}
                    repo={job.repo}
                    busy={busy}
                    onClick={() => onFirst(job)}
                  >
                    <ArrowUpToLine size={14} />
                  </RowAction>
                )}
                <RowAction
                  label={paused ? t("downloads.resume") : t("downloads.pause")}
                  repo={job.repo}
                  busy={busy}
                  onClick={() => (paused ? onResume(job) : onPause(job))}
                >
                  {paused ? <Play size={14} /> : <Pause size={14} />}
                </RowAction>
                <RowAction
                  label={t("downloads.cancel")}
                  repo={job.repo}
                  busy={busy}
                  onClick={() => onCancel(job)}
                >
                  <X size={14} />
                </RowAction>
              </div>
            ) : resumable ? (
              <Reasoned reason={busy ? t("downloads.busyReason") : null}>
                <RowAction
                  label={t("downloads.resume")}
                  repo={job.repo}
                  busy={busy}
                  onClick={() => onResume(job)}
                >
                  <RotateCcw />
                </RowAction>
              </Reasoned>
            ) : job.state === "done" && job.registered ? (
              <Button
                asChild
                size="sm"
                variant="ghost"
                title={t("downloads.openModel")}
              >
                <a
                  href={`#/models/${encodeURIComponent(job.repo)}`}
                  aria-label={`${t("downloads.openModel")} ${job.repo}`}
                >
                  <ArrowUpRight size={14} />
                </a>
              </Button>
            ) : null}
          </>
        );
      },
    },
  ];
}

/** The state lamp; everything that is not the row's own figures sits behind one info popover. */
function JobState({ job }: { job: DownloadJob }) {
  const active = isActive(job);
  const notes = [
    job.error && { tone: "error", text: downloadFailure(job.error) },
    job.error && { tone: "mono", text: job.error },
    job.alreadyPresent && {
      tone: "muted",
      text: t("downloads.alreadyPresent"),
    },
    job.state === "done" &&
      !job.registered &&
      !job.alreadyPresent && {
        tone: "muted",
        text: t("downloads.notRegistered"),
      },
    active &&
      job.activeFiles.length > 0 && {
        tone: "mono",
        text: job.activeFiles.join(", "),
      },
  ].filter(Boolean) as { tone: string; text: string }[];
  return (
    <div data-state-cell="" className="flex items-center justify-center gap-1">
      <StatusDot tone={jobTone(job)} label={jobLabel(job)} />
      {notes.length > 0 && (
        <Popover>
          <PopoverTrigger asChild>
            <IconButton
              size="sm"
              tooltip={false}
              label={t("downloads.details")}
              title={t("downloads.details")}
              icon={<Info />}
            />
          </PopoverTrigger>
          <PopoverContent align="end" className="w-72 space-y-2 text-xs">
            {notes.map((n) => (
              <p
                key={n.text}
                className={`break-words ${n.tone === "error" ? "text-error" : "text-muted-foreground"} ${n.tone === "mono" ? "font-mono" : ""}`}
              >
                {n.text}
              </p>
            ))}
          </PopoverContent>
        </Popover>
      )}
    </div>
  );
}

export default function Downloads({
  connection,
  engine,
}: {
  connection: Connection;
  engine: Engine;
}) {
  const wide = useMinWidth(768);
  const online = engine.status != null;
  const polled = useDownloads(connection, online);
  const [repo, setRepo] = useState(""),
    [revision, setRevision] = useState(""),
    [patterns, setPatterns] = useState(""),
    [pending, setPending] = useState(false),
    [notice, setNotice] = useState(""),
    [error, setError] = useState<ApiError | Error | null>(null);
  const data = polled.data;
  // Palette verb `#/downloads?action=new[&model=repo]`: prefill the repo and focus the field.
  const [focusRepo, setFocusRepo] = useState(0);
  useRouteAction("downloads", (action, q) => {
    if (action !== "new") return;
    const m = q.get("model");
    if (m) setRepo(m);
    setFocusRepo((n) => n + 1);
  });
  useEffect(() => {
    if (focusRepo === 0) return;
    const id = requestAnimationFrame(() =>
      document.getElementById("dl-repo")?.focus(),
    );
    return () => cancelAnimationFrame(id);
  }, [focusRepo, online]);
  const valid = REPO_RE.test(repo.trim());
  const { fit, check } = useRepoFit(
    connection,
    online && valid ? repo.trim() : null,
    revision.trim(),
    parsePatterns(patterns),
  );
  // a model that does not fit is downloaded only when asked for twice
  const [confirm, setConfirm] = useState<DownloadRequest | null>(null);
  const start = (body: DownloadRequest) =>
    void submit(body).then((ok) => {
      if (ok) setRepo("");
    });

  async function submit(body: DownloadRequest): Promise<boolean> {
    setPending(true);
    setError(null);
    setNotice("");
    try {
      const job = await startDownload(connection, body);
      if (job.alreadyPresent)
        setNotice(t("downloads.presentNow", { repo: job.repo }));
      polled.refresh();
      void engine.refresh();
      return true;
    } catch (e) {
      setError(e instanceof Error ? e : new Error(String(e)));
      return false;
    } finally {
      setPending(false);
    }
  }
  const onSubmit = (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!valid || pending) return;
    const p = parsePatterns(patterns);
    const body = {
      repo: repo.trim(),
      ...(revision.trim() ? { revision: revision.trim() } : {}),
      ...(p.length ? { allow_patterns: p } : {}),
    };
    setPending(true);
    void check().then((found) => {
      setPending(false);
      if (found?.memory?.verdict === "wont_fit") setConfirm(body);
      else start(body);
    });
  };
  const act = async (
    send: (c: Connection, id: string) => Promise<unknown>,
    j: DownloadJob,
  ) => {
    try {
      await send(connection, j.id);
      polled.refresh();
    } catch (e) {
      setError(e instanceof Error ? e : new Error(String(e)));
    }
  };
  const resume = (j: DownloadJob) =>
    j.state === "paused"
      ? void act(resumeDownload, j)
      : void submit({
          repo: j.repo,
          ...(j.revision ? { revision: j.revision } : {}),
          ...(j.patterns.length ? { allow_patterns: j.patterns } : {}),
        });
  const cancel = async (j: DownloadJob) => {
    try {
      await cancelDownload(connection, j.id);
      polled.refresh();
    } catch (e) {
      setError(e instanceof Error ? e : new Error(String(e)));
    }
  };
  const shortfall = error ? diskShortfall(error) : null;

  if (polled.unsupported)
    return (
      <DashboardPage data-testid="downloads">
        <PageHead
          title={t("downloads.title")}
          description={t("downloads.description")}
        />
        <UnavailableNotice
          data-testid="downloads-unsupported"
          title={t("downloads.unsupportedTitle")}
          description={t("downloads.unsupportedDescription")}
        />
      </DashboardPage>
    );
  const free = data?.freeBytes ?? null;
  return (
    <DashboardPage data-testid="downloads">
      <PageHead
        title={t("downloads.title")}
        description={t("downloads.description")}
      />
      <SectionCard
        icon={Download}
        title={t("downloads.add.title")}
        description={t("downloads.add.description")}
      >
        <form onSubmit={onSubmit} className="space-y-3">
          <HubSearch
            connection={connection}
            online={online}
            onPick={(r) => {
              setRepo(r);
              setFocusRepo((n) => n + 1);
            }}
          />
          <div className="grid items-start gap-3 @min-[42rem]/page:grid-cols-[minmax(0,3fr)_minmax(0,2fr)_minmax(0,3fr)]">
            <Field
              id="dl-repo"
              label={t("downloads.add.repo")}
              error={
                repo.length > 0 && !valid
                  ? t("downloads.add.repoInvalid")
                  : undefined
              }
            >
              <Input
                value={repo}
                onChange={(e) => setRepo(e.target.value)}
                placeholder="mlx-community/Qwen3-4B-4bit" // i18n-ignore
                autoComplete="off"
                spellCheck={false}
              />
            </Field>
            <Field id="dl-rev" label={t("downloads.add.revision")}>
              <Input
                value={revision}
                onChange={(e) => setRevision(e.target.value)}
                placeholder="main" // i18n-ignore
                autoComplete="off"
                spellCheck={false}
              />
            </Field>
            <Field
              id="dl-patterns"
              label={t("downloads.add.patterns")}
              hint={t("downloads.add.patternsHint")}
            >
              <Input
                value={patterns}
                onChange={(e) => setPatterns(e.target.value)}
                placeholder="*.safetensors, *.json" // i18n-ignore
                autoComplete="off"
                spellCheck={false}
              />
            </Field>
          </div>
          {fit && <FitLines fit={fit} />}
          <div className="flex flex-wrap items-center gap-3">
            <Reasoned
              reason={
                !online
                  ? t("downloads.offlineReason")
                  : !valid
                    ? t("downloads.add.needRepo")
                    : null
              }
            >
              <Button type="submit" disabled={!online || !valid || pending}>
                <Download size={14} />
                {pending
                  ? t("downloads.add.checking")
                  : t("downloads.add.start")}
              </Button>
            </Reasoned>
            <span className="text-xs text-muted-foreground">
              {t("downloads.add.free")} <ByteValue bytes={free} />
            </span>
          </div>
          {shortfall && (
            <div data-testid="disk-shortfall">
              <Alert variant="error" title={t("downloads.disk.title")}>
                {t("downloads.disk.body", {
                  needed: bytesText(shortfall.needed),
                  free: bytesText(shortfall.free),
                })}
              </Alert>
            </div>
          )}
          {notice && (
            <p role="status" className="text-sm text-muted-foreground">
              {notice}
            </p>
          )}
          {error && !shortfall && (
            <div role="alert" className="text-sm text-error">
              <p>{error.message}</p>
              {detailText(error) && (
                <Details label={t("downloads.details")}>
                  <p className="mt-1 whitespace-pre-wrap break-words">
                    {detailText(error)}
                  </p>
                </Details>
              )}
            </div>
          )}
        </form>
        <Dialog open={!!confirm} onOpenChange={(o) => !o && setConfirm(null)}>
          <DialogContent closeLabel={t("downloads.fit.close")}>
            <DialogTitle>{t("downloads.fit.confirmTitle")}</DialogTitle>
            <DialogDescription>
              {t("downloads.fit.confirmBody", { repo: confirm?.repo ?? "" })}
            </DialogDescription>
            {fit && <FitLines fit={fit} />}
            <div className="mt-2 flex justify-end gap-2">
              <Button variant="secondary" onClick={() => setConfirm(null)}>
                {t("downloads.fit.keep")}
              </Button>
              <Button
                onClick={() => {
                  if (confirm) start(confirm);
                  setConfirm(null);
                }}
              >
                {t("downloads.fit.anyway")}
              </Button>
            </div>
          </DialogContent>
        </Dialog>
      </SectionCard>
      <Card className="overflow-hidden p-0">
        {data && data.jobs.length > 0 ? (
          <DataTable
            label={t("shell.page.downloads")}
            columns={jobColumns({
              wide,
              busy: pending,
              onCancel: (x) => void cancel(x),
              onResume: resume,
              onPause: (j) => void act(pauseDownload, j),
              onFirst: (j) => void act(downloadFirst, j),
            })}
            rows={data.jobs}
            rowProps={(j) => ({
              "data-testid": "download-row",
              "data-state": j.state,
            })}
            rowLabel={(j) => j.repo}
            labels={tableLabels()}
            rowHeight={52}
            columnMenu={false}
            // a phone cannot hold the figures beside the name: each job is a card
            responsive
          />
        ) : (
          <StateMessage
            size="panel"
            status={data ? "empty" : "loading"}
            icon={data ? <Download /> : undefined}
            title={
              data ? t("downloads.emptyTitle") : t("downloads.loadingTitle")
            }
            description={data ? t("downloads.emptyDescription") : undefined}
          />
        )}
      </Card>
      {data?.modelsDir && (
        <p className="text-xs text-muted-foreground">
          {t("downloads.dir")}{" "}
          <span className="break-all font-mono">{data.modelsDir}</span>
        </p>
      )}
      {polled.error && (
        <p role="status" className="text-xs text-muted-foreground">
          {t("downloads.pollError")}
        </p>
      )}
      {polled.denied && <AdminKeyButton baseUrl={connection.baseUrl} />}
    </DashboardPage>
  );
}
