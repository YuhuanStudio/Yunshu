import { AdminKeyButton } from "./AdminKeyButton";
import { isEmptyValue, pairText } from "./pair-text.ts";
import { useEffect, useState, type ReactNode } from "react";
import { PageHead } from "./PageHead";
import { useRouteAction } from "./useRouteAction";
import { Details } from "./Details";
import { downloadFailure } from "./load-failure.ts";
import { t } from "./i18n/index.ts";
import {
  Badge,
  Button,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  Card,
  EmptyState,
  Input,
  Label,
  Popover,
  PopoverContent,
  PopoverTrigger,
  Progress,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
} from "@yuhuanowo/yunui";
import { IDBadge } from "@yuhuanowo/yunui/model";
import { Banner, DashboardPage } from "@yuhuanowo/yunui/patterns";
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
import { bytesText, rateText } from "./byte-format";
import { detailText } from "./errors";
import { ByteValue } from "./ByteValue";
import { HubSearch } from "./HubSearch";
import { FitLines, useRepoFit } from "./DownloadFit";
import { Reasoned } from "./Reasoned";
import { Entity, ENTITY_CELL, NUM_CELL, TABLE_CLASS } from "./table-parts";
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
    <Button
      size="icon"
      variant="ghost"
      className="h-8 w-8"
      disabled={busy}
      aria-label={`${label} ${repo}`}
      title={label}
      onClick={onClick}
    >
      {children}
    </Button>
  );
}

function JobRow({
  job,
  busy,
  onCancel,
  onResume,
  onPause,
  onFirst,
}: {
  job: DownloadJob;
  busy: boolean;
  onCancel: (j: DownloadJob) => void;
  onResume: (j: DownloadJob) => void;
  onPause: (j: DownloadJob) => void;
  onFirst: (j: DownloadJob) => void;
}) {
  const pct = percentDone(job),
    active = isActive(job),
    paused = job.state === "paused",
    resumable = job.state === "cancelled" || job.state === "failed";
  // Everything that is not the row's own figures sits behind one info popover, so no row grows a second line.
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
    <Tr data-testid="download-row" data-state={job.state}>
      <Td label={t("downloads.col.repo")} className={ENTITY_CELL}>
        <Entity
          icon={<LocalModelIcon id={job.repo} size={28} />}
          name={
            // a phone has no room for the owner: without it the rows stay tellable apart
            <>
              <span className="hidden sm:inline">
                {job.repo.slice(0, job.repo.indexOf("/") + 1)}
              </span>
              {job.repo.slice(job.repo.indexOf("/") + 1)}
            </>
          }
          title={job.repo}
          badges={
            job.revision ? (
              <Badge variant="secondary" className="shrink-0">
                {job.revision}
              </Badge>
            ) : undefined
          }
          id={
            job.patterns.length > 0 ? (
              <IDBadge text={job.patterns.join(", ")} truncate />
            ) : undefined
          }
        />
      </Td>
      <Td
        label={t("downloads.col.state")}
        className="whitespace-nowrap text-center"
        data-state-cell=""
      >
        <div className="flex items-center justify-center gap-1">
          <StatusDot tone={jobTone(job)} label={jobLabel(job)} />
          {notes.length > 0 && (
            <Popover>
              <PopoverTrigger asChild>
                <Button
                  size="icon"
                  variant="ghost"
                  className="h-6 w-6"
                  aria-label={t("downloads.details")}
                  title={t("downloads.details")}
                >
                  <Info size={13} />
                </Button>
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
      </Td>
      <Td
        label={t("downloads.col.progress")}
        className={NUM_CELL}
        data-testid="download-stats"
      >
        {active || paused || job.state === "done" ? (
          <div className="relative ml-auto w-fit min-w-14 sm:min-w-28">
            <div>
              {isEmptyValue(job.bytesDone) && isEmptyValue(job.bytesTotal) ? (
                // nothing known yet: one dash, not "— / —"
                <span className="text-muted-foreground">—</span>
              ) : (
                <>
                  <ByteValue bytes={job.bytesDone} />
                  <span className="hidden text-xs text-muted-foreground sm:inline">
                    {" / "}
                    <ByteValue bytes={job.bytesTotal} />
                  </span>
                </>
              )}
            </div>
            {pct != null ? (
              <Progress
                className="absolute left-0 right-0 top-full mt-1 h-1"
                value={pct}
                label={t("downloads.progressAria", { repo: job.repo })}
              />
            ) : (
              active && (
                <Progress
                  className="absolute left-0 right-0 top-full mt-1 h-1"
                  indeterminate
                  label={t("downloads.progressAria", { repo: job.repo })}
                />
              )
            )}
          </div>
        ) : (
          <span className="text-muted-foreground">—</span>
        )}
      </Td>
      <Td
        label={t("downloads.col.speed")}
        className={`hidden md:table-cell ${NUM_CELL}`}
        title={t("downloads.rateTitle")}
      >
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
      </Td>
      <Td
        label={t("downloads.col.files")}
        className={`hidden lg:table-cell ${NUM_CELL} text-muted-foreground`}
      >
        {job.filesTotal != null && job.filesTotal > 0
          ? pairText(job.filesDone ?? 0, job.filesTotal)
          : "—"}
      </Td>
      <Td className="w-px whitespace-nowrap pl-1 text-right">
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
            <Button
              size="icon"
              variant="ghost"
              className="h-8 w-8"
              disabled={busy}
              aria-label={`${t("downloads.resume")} ${job.repo}`}
              title={t("downloads.resume")}
              onClick={() => onResume(job)}
            >
              <RotateCcw size={14} />
            </Button>
          </Reasoned>
        ) : job.state === "done" && job.registered ? (
          <Button
            asChild
            size="icon"
            variant="ghost"
            className="h-8 w-8"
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
      </Td>
    </Tr>
  );
}

export default function Downloads({
  connection,
  engine,
}: {
  connection: Connection;
  engine: Engine;
}) {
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
        <form onSubmit={onSubmit} className="space-y-4">
          <HubSearch
            connection={connection}
            online={online}
            onPick={(r) => {
              setRepo(r);
              setFocusRepo((n) => n + 1);
            }}
          />
          <div className="grid gap-4 md:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
            <div className="space-y-1.5">
              <Label htmlFor="dl-repo">{t("downloads.add.repo")}</Label>
              <Input
                id="dl-repo"
                value={repo}
                onChange={(e) => setRepo(e.target.value)}
                placeholder="mlx-community/Qwen3-4B-4bit" // i18n-ignore
                autoComplete="off"
                spellCheck={false}
                aria-invalid={repo.length > 0 && !valid}
              />
              {repo.length > 0 && !valid && (
                <p className="text-xs text-error">
                  {t("downloads.add.repoInvalid")}
                </p>
              )}
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="dl-rev">{t("downloads.add.revision")}</Label>
              <Input
                id="dl-rev"
                value={revision}
                onChange={(e) => setRevision(e.target.value)}
                placeholder="main" // i18n-ignore
                autoComplete="off"
                spellCheck={false}
              />
            </div>
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="dl-patterns">{t("downloads.add.patterns")}</Label>
            <Input
              id="dl-patterns"
              value={patterns}
              onChange={(e) => setPatterns(e.target.value)}
              placeholder="*.safetensors, *.json" // i18n-ignore
              autoComplete="off"
              spellCheck={false}
            />
            <p className="text-xs text-muted-foreground">
              {t("downloads.add.patternsHint")}
            </p>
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
            <div className="space-y-2" data-testid="disk-shortfall">
              <Banner tone="critical" title={t("downloads.disk.title")} />
              <p className="text-sm">
                {t("downloads.disk.body", {
                  needed: bytesText(shortfall.needed),
                  free: bytesText(shortfall.free),
                })}
              </p>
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
          <Table scrollLabel={t("downloads.col.repo")} className={TABLE_CLASS}>
            <Thead>
              <Tr>
                <Th className="w-full">{t("downloads.col.repo")}</Th>
                <Th className="text-center w-[1%] whitespace-nowrap">
                  {t("downloads.col.state")}
                </Th>
                <Th className="w-[1%] whitespace-nowrap" align="right">
                  {t("downloads.col.progress")}
                </Th>
                <Th
                  align="right"
                  className="hidden md:table-cell w-[1%] whitespace-nowrap"
                >
                  {t("downloads.col.speed")}
                </Th>
                <Th
                  align="right"
                  className="hidden lg:table-cell w-[1%] whitespace-nowrap"
                >
                  {t("downloads.col.files")}
                </Th>
                <Th className="w-[1%] whitespace-nowrap">
                  <span className="sr-only">{t("downloads.col.actions")}</span>
                </Th>
              </Tr>
            </Thead>
            <Tbody>
              {data.jobs.map((j) => (
                <JobRow
                  key={j.id}
                  job={j}
                  busy={pending}
                  onCancel={(x) => void cancel(x)}
                  onResume={resume}
                  onPause={(j) => void act(pauseDownload, j)}
                  onFirst={(j) => void act(downloadFirst, j)}
                />
              ))}
            </Tbody>
          </Table>
        ) : (
          <EmptyState
            size="inline"
            icon={<Download size={22} />}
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
