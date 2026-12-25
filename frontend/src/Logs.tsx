import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { FRESH_ROW, useFreshIds } from "./fresh-rows";
import { PageHead } from "./PageHead";
import {
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import {
  Button,
  Card,
  CustomSelect,
  EmptyState,
  IconButton,
  Input,
  SegmentedTray,
} from "@yuhuanowo/yunui";
import { DashboardPage } from "@yuhuanowo/yunui/patterns";
import {
  ArrowDownToLine,
  Copy,
  Download,
  Pause,
  Play,
  Search,
} from "lucide-react";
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
import { UnavailableNotice, clock, dateTime, number } from "./ui";
import { copyText } from "./secure-context.ts";

const CLIENT_CAP = 4000;
/** Rows in the DOM: the newest ones. "Show earlier" reveals more; copy and download still take every record. */
const WINDOW_ROWS = 300;
const RING_LIMIT = 2000;
/** A following window that has grown past this many rows is trimmed back to WINDOW_ROWS in one step. */
const TRIM_ROWS = WINDOW_ROWS * 3;
/** Earlier engine processes whose lines stay readable after a restart (newest blocks win). */
const MAX_PREVIOUS = 3;
type PreviousBlock = { endedAt: number; records: LogRecord[] };
const LEVELS = ["all", "INFO", "WARNING", "ERROR"] as const;
type LevelChoice = (typeof LEVELS)[number];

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
const levelTone = (level: string) =>
  level === "ERROR" || level === "CRITICAL"
    ? "text-error"
    : level === "WARNING" || level === "WARN"
      ? "text-warning"
      : "text-muted-foreground";
const stamp = (r: LogRecord) =>
  `${clock(r.t * 1000)}.${String(Math.floor((r.t % 1) * 1000)).padStart(3, "0")}`;

const LogRow = memo(function LogRow({
  r,
  isFresh,
  onCopy,
}: {
  r: LogRecord;
  isFresh: boolean;
  onCopy: (value: string, message: string) => void;
}) {
  return (
    <div
      data-row-actions
      className={`group flex flex-wrap items-center gap-x-3 px-4 py-1 text-xs hover:bg-muted/40 ${isFresh ? FRESH_ROW : ""}`}
    >
      <span className="w-[6.75rem] shrink-0 tabular-nums text-muted-foreground">
        {stamp(r)}
      </span>
      <span className={`w-14 shrink-0 ${levelTone(r.level)}`}>
        {levelName(r.level)}
      </span>
      <span
        title={r.logger}
        className="hidden max-w-40 shrink-0 truncate text-muted-foreground md:inline"
      >
        {r.logger}
      </span>
      <IconButton
        icon={<Copy size={12} />}
        label={t("logs.action.copyLine")}
        onClick={() => onCopy(formatLine(r), t("logs.copiedLine"))}
        className="order-2 ml-auto h-5 w-5 min-h-0 min-w-0 text-muted-foreground opacity-0 transition-opacity hover:text-foreground focus-visible:opacity-100 group-hover:opacity-100 max-sm:w-8 md:order-last [@media(hover:none)]:opacity-60"
      />
      <span className="order-3 min-w-0 basis-full break-words font-mono md:order-none md:basis-0 md:flex-1">
        {r.msg}
      </span>
    </div>
  );
});

type Load = "loading" | "ready" | "missing" | "denied" | "error";
type Live = "off" | "connecting" | "live" | "polling" | "reconnecting";

export default function Logs({ connection }: { connection: Connection }) {
  const range = useHashRange();
  const [level, setLevel] = useState<LevelChoice>("all"),
    [text, setText] = useState(""),
    [query, setQuery] = useState(""),
    [span, setSpan] = useState("all"),
    [paused, setPaused] = useState(false),
    [follow, setFollow] = useState(true),
    [records, setRecords] = useState<LogRecord[]>([]),
    [load, setLoad] = useState<Load>("loading"),
    [live, setLive] = useState<Live>("off"),
    [dropped, setDropped] = useState(0),
    [unseen, setUnseen] = useState(0),
    [shown, setShown] = useState(WINDOW_ROWS),
    [previous, setPrevious] = useState<PreviousBlock[]>([]),
    [showPrevious, setShowPrevious] = useState(false),
    [note, setNote] = useState<string | null>(null);
  const cursor = useRef(0),
    scroller = useRef<HTMLDivElement | null>(null),
    followRef = useRef(true);
  followRef.current = follow;
  const windowed = range != null;

  useEffect(() => {
    const id = setTimeout(() => setQuery(text.trim()), 300);
    return () => clearTimeout(id);
  }, [text]);

  // The latest list lives in a ref too, so the unseen counter is bumped once per batch:
  // a side effect inside a state updater would run twice under StrictMode.
  const recordsRef = useRef<LogRecord[]>([]);
  recordsRef.current = records;
  const fresh = useFreshIds(records.map((r) => String(r.id)));
  const append = useCallback((incoming: LogRecord[]) => {
    if (!incoming.length) return;
    const prev = recordsRef.current;
    const seen = new Set(prev.slice(-incoming.length - 50).map((r) => r.id));
    const fresh = incoming.filter((r) => !seen.has(r.id));
    if (!fresh.length) return;
    if (!followRef.current) setUnseen((n) => n + fresh.length);
    // The window is the newest `shown` rows: grow it by what was appended, following or not. A window of fixed size
    // drops the oldest row per appended row, which slides every visible row up by one row height (a layout shift);
    // the window is trimmed in one step instead (see TRIM_ROWS), anchored at the bottom, where nothing visible moves.
    setShown((n) => n + fresh.length);
    const next = prev.concat(fresh);
    recordsRef.current =
      next.length > CLIENT_CAP ? next.slice(-CLIENT_CAP) : next;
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
    setUnseen(0);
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
    setUnseen(0);
    setPrevious([]);
    fetchLogs(
      connection,
      {
        level: level === "all" ? undefined : level,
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
        setShown(WINDOW_ROWS);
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
    level,
    query,
    sinceFor,
    range,
    keyEpoch,
  ]);

  // Live tail: SSE with the bearer header; polls the same cursor when streaming is not offered.
  const streaming = load === "ready" && !paused && !windowed;
  useEffect(() => {
    if (!streaming) {
      setLive("off");
      return;
    }
    const controller = new AbortController();
    const filters = {
      level: level === "all" ? undefined : level,
      q: query || undefined,
    };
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
    level,
    query,
    append,
    restarted,
  ]);

  // Following, a window that has outgrown TRIM_ROWS is cut back to WINDOW_ROWS in one step (the newest rows stay).
  useLayoutEffect(() => {
    if (follow && shown > TRIM_ROWS) setShown(WINDOW_ROWS);
  }, [follow, shown]);
  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && follow) el.scrollTop = el.scrollHeight;
  }, [records, follow, load, shown]);

  const onScroll = () => {
    const el = scroller.current;
    if (!el) return;
    const atEnd = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
    setFollow(atEnd);
    if (atEnd) setUnseen(0);
  };
  const jump = () => {
    setFollow(true);
    setUnseen(0);
    const el = scroller.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    // The list may sit partly below the page's fold: after the newest rows render, scroll the page so
    // the list's bottom (its newest line) is on screen too. Done by hand: WebKit's scrollIntoView on
    // a row moved only the list, not the page around it.
    requestAnimationFrame(() => {
      el.scrollTop = el.scrollHeight;
      let page = el.parentElement;
      while (page && !/auto|scroll/.test(getComputedStyle(page).overflowY))
        page = page.parentElement;
      if (!page) return;
      // the page's bottom padding is the room the floating status islands take
      const below =
        el.getBoundingClientRect().bottom -
        (page.getBoundingClientRect().bottom -
          parseFloat(getComputedStyle(page).paddingBottom || "0"));
      if (below > 0) page.scrollTop += below;
    });
  };
  const copy = useCallback((value: string, message: string) => {
    const show = (m: string) => {
      setNote(m);
      setTimeout(() => setNote((n) => (n === m ? null : n)), 2200);
    };
    void copyText(value)
      .then(() => show(message))
      .catch(() => show(t("logs.copyFailed")));
  }, []);
  const hidden = Math.max(0, records.length - shown);
  const visible = hidden ? records.slice(-shown) : records;
  // Revealing earlier rows grows the list above the viewport: keep what the reader was looking at in place.
  const anchor = useRef<number | null>(null);
  const showEarlier = () => {
    anchor.current = scroller.current?.scrollHeight ?? null;
    setShown((n) => n + WINDOW_ROWS);
  };
  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && anchor.current !== null) {
      el.scrollTop += el.scrollHeight - anchor.current;
      anchor.current = null;
    }
  }, [shown]);
  const lines = () => records.map(formatLine).join("\n");
  const download = () =>
    saveBlob(
      `yunshu-logs-${new Date().toISOString().replace(/[:.]/g, "-")}.log`,
      new Blob([lines() + "\n"], { type: "text/plain;charset=utf-8" }),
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
              : paused
                ? t("logs.live.paused")
                : "";

  if (load === "missing" || load === "denied" || load === "error") {
    const kind = load === "missing" ? "missing" : load;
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
    <DashboardPage width="7xl" data-testid="logs">
      <PageHead
        title={t("logs.page.title")}
        description={t("logs.page.description")}
        actions={[
          {
            key: "copy",
            primary: true,
            icon: <Copy size={13} />,
            label: t("logs.action.copyVisible"),
            disabled: !records.length,
            onSelect: () =>
              copy(lines(), t("logs.copiedAll", { count: records.length })),
          },
          {
            key: "download",
            icon: <Download size={13} />,
            label: t("logs.action.download"),
            disabled: !records.length,
            onSelect: download,
          },
        ]}
      />
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Input
            className="w-64 max-w-full"
            aria-label={t("logs.search.aria")}
            icon={<Search size={14} />}
            placeholder={t("logs.search.placeholder")}
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
          <SegmentedTray<LevelChoice>
            aria-label={t("logs.level.aria")}
            value={level}
            onChange={setLevel}
            options={LEVELS.map((v) => ({
              value: v,
              label: v === "all" ? t("logs.level.all") : levelName(v),
            }))}
          />
          <CustomSelect
            className="w-40 [&_button]:h-8 [&_button]:text-xs"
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
        </div>
        <div className="flex items-center gap-2">
          <span
            role="status"
            data-testid="logs-live"
            className="order-last min-w-24 text-xs text-muted-foreground"
          >
            {liveText}
          </span>
          <Button
            size="sm"
            variant="secondary"
            disabled={windowed}
            title={windowed ? t("logs.pause.windowWhy") : undefined}
            onClick={() => setPaused((p) => !p)}
          >
            {paused ? <Play size={13} /> : <Pause size={13} />}
            {paused ? t("logs.action.resume") : t("logs.action.pause")}
          </Button>
        </div>
      </div>
      <Card className="relative overflow-hidden p-0">
        {load === "ready" && previous.length > 0 && (
          <div
            className="border-b border-border bg-muted/20"
            data-testid="logs-previous"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 text-xs text-muted-foreground">
              <span>
                {t("logs.previous.title", {
                  count: number(
                    previous.reduce((n, b) => n + b.records.length, 0),
                    0,
                  ),
                })}
              </span>
              <Button
                size="sm"
                variant="secondary"
                aria-expanded={showPrevious}
                onClick={() => setShowPrevious((v) => !v)}
              >
                {showPrevious
                  ? t("logs.previous.hide")
                  : t("logs.previous.show")}
              </Button>
            </div>
            {showPrevious && (
              <div
                tabIndex={0}
                aria-label={t("logs.previous.aria")}
                data-testid="logs-previous-list"
                className="max-h-72 overflow-y-auto py-1 opacity-75"
              >
                {previous.map((block, i) => (
                  <div key={`${block.endedAt}-${i}`}>
                    <div className="flex items-center justify-between gap-2 px-4 py-1 text-xs text-muted-foreground">
                      <span>
                        {t("logs.previous.ended", {
                          at: dateTime(block.endedAt),
                          count: number(block.records.length, 0),
                        })}
                      </span>
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={() =>
                          copy(
                            block.records.map(formatLine).join("\n"),
                            t("logs.copiedAll", {
                              count: block.records.length,
                            }),
                          )
                        }
                      >
                        <Copy size={13} />
                        {t("logs.previous.copy")}
                      </Button>
                    </div>
                    {block.records.slice(-WINDOW_ROWS).map((r) => (
                      <LogRow
                        key={`p${i}-${r.id}`}
                        r={r}
                        isFresh={false}
                        onCopy={copy}
                      />
                    ))}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
        {load === "ready" && records.length > 0 ? (
          <div
            ref={scroller}
            onScroll={onScroll}
            data-testid="logs-scroller"
            tabIndex={0}
            aria-label={t("logs.list.aria")}
            className="h-[60dvh] min-h-80 overflow-y-auto py-1"
          >
            {hidden > 0 && (
              <div className="px-4 py-1">
                <Button size="sm" variant="secondary" onClick={showEarlier}>
                  {t("logs.action.showEarlier", {
                    count: number(Math.min(hidden, WINDOW_ROWS), 0),
                    hidden: number(hidden, 0),
                  })}
                </Button>
              </div>
            )}
            {visible.map((r) => (
              <LogRow
                key={r.id}
                r={r}
                isFresh={fresh(String(r.id))}
                onCopy={copy}
              />
            ))}
          </div>
        ) : (
          <div className="min-h-80 py-8">
            {load === "loading" ? (
              <p className="px-4 text-center text-sm text-muted-foreground">
                {t("logs.state.loading")}
              </p>
            ) : (
              <EmptyState
                size="inline"
                title={t("logs.state.emptyTitle")}
                description={
                  query || level !== "all" || span !== "all" || windowed
                    ? t("logs.state.emptyFiltered")
                    : t("logs.state.emptyBody")
                }
              />
            )}
          </div>
        )}
        {!follow && load === "ready" && records.length > 0 && (
          <Button
            size="sm"
            className="absolute bottom-12 right-4 shadow-md"
            onClick={jump}
          >
            <ArrowDownToLine size={13} />
            {unseen > 0
              ? t("logs.action.jumpNew", { count: number(unseen, 0) })
              : t("logs.action.jump")}
          </Button>
        )}
        <div className="flex min-h-9 flex-wrap items-center justify-between gap-x-4 gap-y-1 bg-muted/30 px-4 py-2 text-xs text-muted-foreground">
          <span className="tabular-nums">
            {t("logs.footer.counts", {
              count: number(records.length, 0),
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
        </div>
        <p
          className="px-4 py-2 text-xs text-muted-foreground"
          data-testid="logs-redaction"
        >
          {t("logs.note.redaction", { capacity: number(RING_LIMIT, 0) })}
        </p>
      </Card>
    </DashboardPage>
  );
}
