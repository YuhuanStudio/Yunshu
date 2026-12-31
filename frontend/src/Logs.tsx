import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { PageHead } from "./PageHead";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Card, StateMessage } from "@yuhuanowo/yunui";
import {
  DashboardPage,
  LogViewer,
  type LogLine,
  type LogViewerLabels,
  SectionCard,
} from "@yuhuanowo/yunui/patterns";
import { Copy, Download, History } from "lucide-react";
import { ApiError, type Connection } from "./api";
import {
  cursorStale,
  fetchLogs,
  formatLine,
  resumeCursor,
  streamLogs,
  type LogRecord,
} from "./admin-logs-api";
import { saveBlob } from "./save-blob";
import { has, t, tr } from "./i18n/index.ts";
import { UnavailableNotice, clock, dateTime, number, SmallSelect } from "./ui";
import { copyText } from "./secure-context.ts";

/** Lines held in the browser; trimmed in steps, so that the viewer's blocks are not redrawn on every new line. */
const CLIENT_CAP = 4000;
const CAP_SLACK = 500;
const RING_LIMIT = 2000;
/** Earlier engine processes whose lines stay readable after a restart (newest blocks win). */
const MAX_PREVIOUS = 3;
type PreviousBlock = { endedAt: number; records: LogRecord[] };

function parseRange(hash: string): { from: number; to: number } | null {
  const m = /^#\/logs\/range\/(\d+(?:\.\d+)?)\/(\d+(?:\.\d+)?)$/.exec(hash);
  return m ? { from: Number(m[1]), to: Number(m[2]) } : null;
}
function useHashRange() {
  const [range, setRange] = useState(() => parseRange(location.hash));
  useEffect(() => {
    const fn = () => {
      const next = parseRange(location.hash);
      // the same window keeps its object, so the fetch keyed on it does not run again
      setRange((cur) =>
        cur && next && cur.from === next.from && cur.to === next.to
          ? cur
          : next,
      );
    };
    // A hash written between the first render and this effect fired its hashchange before anyone listened.
    fn();
    addEventListener("hashchange", fn);
    return () => removeEventListener("hashchange", fn);
  }, []);
  return range;
}

const levelName = (level: string) =>
  has(`logs.level.${level}`) ? tr(`logs.level.${level}`) : level;
const stamp = (r: LogRecord) =>
  `${clock(r.t * 1000)}.${String(Math.floor((r.t % 1) * 1000)).padStart(3, "0")}`;

/** One object per record: the viewer redraws a row only when its line is another object. */
const lineCache = new WeakMap<LogRecord, LogLine>();
function lineOf(r: LogRecord): LogLine {
  let line = lineCache.get(r);
  if (!line) {
    line = {
      id: r.id,
      time: stamp(r),
      level: r.level,
      source: r.logger,
      text: r.msg,
    };
    lineCache.set(r, line);
  }
  return line;
}

const logLabels = (): LogViewerLabels => ({
  region: t("logs.list.aria"),
  levels: t("logs.level.aria"),
  level: levelName,
  search: t("logs.search.placeholder"),
  clearSearch: t("logs.search.clear"),
  previous: t("logs.search.previous"),
  next: t("logs.search.next"),
  matches: (at, total) => t("logs.search.matches", { at, total }),
  noMatches: t("logs.search.none"),
  pause: t("logs.action.pause"),
  resume: t("logs.action.resume"),
  waiting: (count) => t("logs.live.waiting", { count }),
  wrap: t("logs.action.wrap"),
  copyShown: t("logs.action.copyShown"),
  copyLine: t("logs.action.copyLine"),
  copied: t("logs.action.copied"),
  copyFailed: t("logs.copyFailed"),
  showData: t("logs.action.showData"),
  hideData: t("logs.action.hideData"),
  jump: t("logs.action.jump"),
  newLines: (count) => t("logs.action.jumpNew", { count: number(count, 0) }),
  loading: t("logs.state.loading"),
  empty: t("logs.state.emptyTitle"),
  filtered: t("logs.state.emptyFiltered"),
});

type Load = "loading" | "ready" | "missing" | "denied" | "error";
type Live = "off" | "connecting" | "live" | "polling" | "reconnecting";

export default function Logs({ connection }: { connection: Connection }) {
  const range = useHashRange();
  const [levels, setLevels] = useState<string[]>([]),
    [text, setText] = useState(""),
    [query, setQuery] = useState(""),
    [span, setSpan] = useState("all"),
    [paused, setPaused] = useState(false),
    [follow, setFollow] = useState(true),
    [records, setRecords] = useState<LogRecord[]>([]),
    [load, setLoad] = useState<Load>("loading"),
    [live, setLive] = useState<Live>("off"),
    [dropped, setDropped] = useState(0),
    [previous, setPrevious] = useState<PreviousBlock[]>([]),
    [attempt, setAttempt] = useState(0);
  const cursor = useRef(0);
  const windowed = range != null;

  useEffect(() => {
    const id = setTimeout(() => setQuery(text.trim()), 300);
    return () => clearTimeout(id);
  }, [text]);

  // The latest list lives in a ref too: batches arrive faster than state settles.
  const recordsRef = useRef<LogRecord[]>([]);
  recordsRef.current = records;
  const append = useCallback((incoming: LogRecord[]) => {
    if (!incoming.length) return;
    const prev = recordsRef.current;
    const seen = new Set(prev.slice(-incoming.length - 50).map((r) => r.id));
    const fresh = incoming.filter((r) => !seen.has(r.id));
    if (!fresh.length) return;
    const next = prev.concat(fresh);
    recordsRef.current =
      next.length > CLIENT_CAP + CAP_SLACK ? next.slice(-CLIENT_CAP) : next;
    setRecords(recordsRef.current);
  }, []);

  // The engine restarted: its ids began again, so the old rows (and their ids) no longer belong to the
  // tail. They are kept as their own block (the crash trace is not in the new process's ring).
  const restarted = useCallback(() => {
    const old = recordsRef.current;
    if (old.length)
      setPrevious((blocks) =>
        [...blocks, { endedAt: Date.now(), records: old }].slice(-MAX_PREVIOUS),
      );
    cursor.current = 0;
    recordsRef.current = [];
    setRecords([]);
  }, []);

  const sinceFor = useCallback(
    () =>
      range
        ? range.from
        : span === "5m"
          ? Date.now() / 1000 - 300
          : span === "1h"
            ? Date.now() / 1000 - 3600
            : undefined,
    [range, span],
  );

  // First page (and every filter change): one query, newest records last.
  const keyEpoch = useAdminKeyEpoch();
  useEffect(() => {
    const controller = new AbortController();
    setLoad("loading");
    setPrevious([]);
    fetchLogs(
      connection,
      {
        q: query || undefined,
        since: sinceFor(),
        limit: RING_LIMIT,
      },
      controller.signal,
    )
      .then((page) => {
        if (controller.signal.aborted) return;
        const end = range ? range.to + 1 : Infinity;
        setRecords(page.records.filter((r) => r.t <= end));
        cursor.current = page.next_id;
        setDropped(page.dropped);
        setLoad("ready");
        setFollow(!range);
      })
      .catch((e: unknown) => {
        if (controller.signal.aborted) return;
        const code = e instanceof ApiError ? e.status : undefined;
        setLoad(
          code === 404 || code === 405
            ? "missing"
            : code === 401 || code === 403
              ? "denied"
              : "error",
        );
      });
    return () => controller.abort();
  }, [
    connection.baseUrl,
    connection.token,
    query,
    sinceFor,
    range,
    keyEpoch,
    attempt,
  ]);

  // Live tail: SSE with the bearer header; polls the same cursor when streaming is not offered.
  // Pause holds the view (the viewer counts what waits): the stream goes on, so no line is lost to the ring.
  const streaming = load === "ready" && !windowed;
  useEffect(() => {
    if (!streaming) {
      setLive("off");
      return;
    }
    const controller = new AbortController();
    const filters = { q: query || undefined };
    const sleep = (ms: number) =>
      new Promise<void>((done) => {
        const id = setTimeout(done, ms);
        controller.signal.addEventListener("abort", () => {
          clearTimeout(id);
          done();
        });
      });
    (async () => {
      let poll = false;
      setLive("connecting");
      while (!controller.signal.aborted) {
        if (!poll) {
          try {
            const resumed = await resumeCursor(
              connection,
              cursor.current,
              controller.signal,
            );
            if (controller.signal.aborted) return;
            if (resumed !== cursor.current) restarted();
          } catch {
            /* the stream below reports an unreachable engine */
          }
          let batch: LogRecord[] = [];
          const flush = setInterval(() => {
            if (!batch.length) return;
            const out = batch;
            batch = [];
            append(out);
          }, 150);
          try {
            await streamLogs(
              connection,
              { ...filters, since_id: cursor.current },
              (r) => {
                cursor.current = Math.max(cursor.current, r.id);
                batch.push(r);
              },
              controller.signal,
              () => setLive("live"),
            );
          } catch (e) {
            const code = e instanceof ApiError ? e.status : undefined;
            if (code === 404 || code === 405) poll = true;
          } finally {
            clearInterval(flush);
            append(batch);
          }
          if (controller.signal.aborted) return;
          if (!poll) setLive("reconnecting");
        } else {
          setLive("polling");
          try {
            const page = await fetchLogs(
              connection,
              { ...filters, since_id: cursor.current, limit: RING_LIMIT },
              controller.signal,
            );
            if (cursorStale(cursor.current, page.next_id)) {
              restarted();
              continue;
            }
            cursor.current = Math.max(cursor.current, page.next_id);
            append(page.records);
          } catch {
            /* try again on the next tick */
          }
        }
        await sleep(poll ? 2000 : 1500);
      }
    })();
    return () => controller.abort();
  }, [
    streaming,
    connection.baseUrl,
    connection.token,
    query,
    append,
    restarted,
  ]);

  const [note, say] = useState<string | null>(null);
  const copy = useCallback((value: string, message: string) => {
    const show = (m: string) => {
      say(m);
      setTimeout(() => say((n) => (n === m ? null : n)), 2200);
    };
    void copyText(value)
      .then(() => show(message))
      .catch(() => show(t("logs.copyFailed")));
  }, []);
  const lines = useMemo(() => records.map(lineOf), [records]);
  /** What the level filters leave: the same records the viewer shows. */
  const chosen = () =>
    levels.length ? records.filter((r) => levels.includes(r.level)) : records;
  const shownCount = chosen().length;
  const asText = () => chosen().map(formatLine).join("\n");
  const download = () =>
    saveBlob(
      `yunshu-logs-${new Date().toISOString().replace(/[:.]/g, "-")}.log`,
      new Blob([asText() + "\n"], { type: "text/plain;charset=utf-8" }),
    );

  const liveText =
    live === "live"
      ? t("logs.live.live")
      : live === "polling"
        ? t("logs.live.polling")
        : live === "reconnecting"
          ? t("logs.live.reconnecting")
          : live === "connecting"
            ? t("logs.live.connecting")
            : windowed
              ? t("logs.live.window")
              : "";
  const statusText = paused && !windowed ? t("logs.live.paused") : liveText;

  if (load === "error")
    return (
      <DashboardPage width="7xl" data-testid="logs">
        <PageHead
          title={t("logs.page.title")}
          description={t("logs.page.description")}
        />
        <Card>
          <StateMessage
            size="panel"
            status="error"
            data-testid="logs-unavailable"
            title={t("logs.state.errorTitle")}
            description={t("logs.state.errorBody")}
            onRetry={() => setAttempt((n) => n + 1)}
            retryLabel={t("models.table.retry")}
          />
        </Card>
      </DashboardPage>
    );
  if (load === "missing" || load === "denied") {
    const kind = load;
    return (
      <DashboardPage width="7xl" data-testid="logs">
        <PageHead
          title={t("logs.page.title")}
          description={t("logs.page.description")}
        />
        {/* i18n-keys: logs.state. */}
        <UnavailableNotice
          data-testid="logs-unavailable"
          title={t(`logs.state.${kind}Title`)}
          description={t(`logs.state.${kind}Body`)}
          adminKey={kind === "denied" ? connection.baseUrl : undefined}
        />
      </DashboardPage>
    );
  }

  return (
    <DashboardPage width="7xl" className="max-w-none!" data-testid="logs">
      <PageHead
        title={t("logs.page.title")}
        description={t("logs.page.description")}
        actions={[
          {
            key: "copy",
            primary: true,
            icon: <Copy size={13} />,
            label: t("logs.action.copyVisible"),
            disabled: !shownCount,
            onSelect: () =>
              copy(asText(), t("logs.copiedAll", { count: shownCount })),
          },
          {
            key: "download",
            icon: <Download size={13} />,
            label: t("logs.action.download"),
            disabled: !shownCount,
            onSelect: download,
          },
        ]}
      />
      {load === "ready" && previous.length > 0 && (
        <SectionCard
          collapsible
          defaultOpen={false}
          icon={<History />}
          data-testid="logs-previous"
          title={t("logs.previous.title", {
            count: number(
              previous.reduce((n, b) => n + b.records.length, 0),
              0,
            ),
          })}
        >
          <div className="space-y-3" data-testid="logs-previous-list">
            {previous.map((block) => (
              <div key={block.endedAt}>
                <p className="mb-1 text-xs text-muted-foreground">
                  {t("logs.previous.ended", {
                    at: dateTime(block.endedAt),
                    count: number(block.records.length, 0),
                  })}
                </p>
                <LogViewer
                  aria-label={t("logs.previous.aria")}
                  lines={block.records.map(lineOf)}
                  heightClass="h-56"
                  defaultFollowing={false}
                  labels={{
                    ...logLabels(),
                    region: t("logs.previous.aria"),
                    copyShown: t("logs.previous.copy"),
                  }}
                />
              </div>
            ))}
          </div>
        </SectionCard>
      )}
      <LogViewer
        data-testid="logs-viewer"
        lines={lines}
        // the page is this one viewer: it takes the window but for the bar, its own row of filters and the lines below
        heightClass="h-[calc(100dvh-var(--app-top)-var(--app-bottom)-14rem)] min-h-80 max-sm:h-[calc(100dvh-var(--app-top)-var(--app-bottom)-18rem)]"
        query={text}
        onQueryChange={setText}
        levelFilter={levels}
        onLevelFilterChange={setLevels}
        following={follow}
        onFollowingChange={setFollow}
        paused={paused}
        onPausedChange={setPaused}
        loading={load === "loading"}
        labels={logLabels()}
        empty={
          <StateMessage
            size="panel"
            title={t("logs.state.emptyTitle")}
            description={
              query || span !== "all" || windowed
                ? t("logs.state.emptyFiltered")
                : t("logs.state.emptyBody")
            }
          />
        }
        toolbar={
          <>
            <SmallSelect
              aria-label={t("logs.span.aria")}
              className="w-40"
              value={windowed ? "window" : span}
              onChange={(v) => {
                if (v === "window") return;
                if (windowed) location.hash = "#/logs";
                setSpan(v);
              }}
              options={[
                { value: "all", label: t("logs.span.all") },
                { value: "5m", label: t("logs.span.5m") },
                { value: "1h", label: t("logs.span.1h") },
                ...(range
                  ? [
                      {
                        value: "window",
                        label: t("logs.span.window", {
                          from: clock(range.from * 1000),
                          to: clock(range.to * 1000),
                        }),
                      },
                    ]
                  : []),
              ]}
            />
            <span
              role="status"
              data-testid="logs-live"
              className="ms-2 min-w-24 text-xs text-muted-foreground"
              title={windowed ? t("logs.pause.windowWhy") : undefined}
            >
              {statusText}
            </span>
          </>
        }
      />
      <div className="text-xs text-muted-foreground">
        <p className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
          <span className="tabular-nums">
            {t("logs.footer.counts", {
              count: number(shownCount, 0),
              capacity: number(RING_LIMIT, 0),
            })}
            {dropped > 0
              ? ` · ${t("logs.footer.dropped", { count: number(dropped, 0) })}`
              : ""}
            {records.length
              ? ` · ${t("logs.footer.span", {
                  from: dateTime(records[0].t * 1000),
                })}`
              : ""}
          </span>
          <span role="status">{note ?? ""}</span>
        </p>
        <p className="mt-1" data-testid="logs-redaction">
          {t("logs.note.redaction", { capacity: number(RING_LIMIT, 0) })}
        </p>
      </div>
    </DashboardPage>
  );
}
