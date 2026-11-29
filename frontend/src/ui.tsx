import { lazyPart } from "./lazy-page";
import { nameOf } from "./model-directory";
import {
  Alert,
  Button,
  Card,
  Input,
  PasswordInput,
  Spinner,
  Switch,
} from "@yuhuanowo/yunui";
import { Banner, StatusPill } from "@yuhuanowo/yunui/patterns";
import { HugWidth } from "./HugWidth";
import { Check, Copy, RefreshCw, type LucideIcon } from "lucide-react";
import {
  Suspense,
  useEffect,
  useState,
  type HTMLAttributes,
  type ReactNode,
} from "react";
import type { EngineStatus } from "./api";
import { t } from "./i18n/index.ts";
import type { useEngine } from "./useEngine";
import { offlineCause } from "./errors";
import { isCalm } from "./outage-view";
import { uptimeText } from "./footer-status";
export type Engine = ReturnType<typeof useEngine>;
export type Model = EngineStatus["models"][number];
export {
  number,
  fixed,
  clock,
  clockShort,
  elapsed,
  percent,
  gb,
  bytes,
  relative,
  dateTime,
} from "./i18n/format.ts";
import { clock, clockShort, elapsed, number } from "./i18n/format.ts";
/**
 * A numeric slot that keeps its width: tabular figures plus a reserved minimum
 * width in `ch`, so a value that changes length (or is briefly "—") never moves
 * what sits beside it. Use for every polled number that is not in a table cell.
 */
export function Slot({
  ch,
  align = "left",
  className = "",
  children,
}: {
  ch: number;
  align?: "left" | "right";
  className?: string;
  children: ReactNode;
}) {
  return (
    <span
      className={`inline-block whitespace-nowrap tabular-nums ${align === "right" ? "text-right" : "text-left"} ${className}`}
      style={{ minWidth: `${ch}ch` }}
    >
      {children}
    </span>
  );
}
/** The name to show for a model id: the engine's display name when the directory knows the id, else the id. */
export const modelLabel = (id: string) => nameOf(id);
export const isOnline = (engine: Engine) => engine.phase === "online";
/** Ticks once a second while `enabled`, otherwise holds still (no timer, no re-render). */
export function useNow(enabled: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!enabled) return;
    setNow(Date.now());
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [enabled]);
  return now;
}

/** The unlock form of a refused token: in place, so the page behind it stays. */
function TokenPrompt({
  onToken,
}: {
  onToken: (token: string, remember: boolean) => void;
}) {
  const [token, setToken] = useState(""),
    [remember, setRemember] = useState(false);
  const submit = () => token.trim() && onToken(token.trim(), remember);
  return (
    <form
      className="flex flex-wrap items-center gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <PasswordInput
        className="w-full sm:w-64"
        autoComplete="off"
        value={token}
        onChange={(e) => setToken(e.target.value)}
        placeholder={t("common.unlock.placeholder")}
        aria-label={t("common.unlock.label")}
        labels={{
          show: t("settings.connection.showToken"),
          hide: t("settings.connection.hideToken"),
        }}
      />
      <label className="flex items-center gap-2 text-xs text-muted-foreground">
        <Switch
          label={t("common.unlock.remember")}
          checked={remember}
          onCheckedChange={setRemember}
        />
        {t("common.unlock.remember")}
      </label>
      <Button size="sm" type="submit" disabled={!token.trim()}>
        {t("common.unlock.submit")}
      </Button>
    </form>
  );
}

/** The status band's capsule box (YunUI StatusPill + this padding and shadow): every capsule on the island row uses it. */
export const ISLAND_CAPSULE =
  "relative px-3 py-1.5 shadow-[0_6px_20px_-8px_rgb(0_0_0/0.35)]";

export function ConnectionState({
  engine,
  configure,
  onToken,
  note,
}: {
  engine: Engine;
  configure: () => void;
  /** Set when the console can take a token in place; the banner then shows the unlock form. */
  onToken?: (token: string, remember: boolean) => void;
  /** The age of the data the page still shows, as a short phrase: a calm outage is one line with it. */
  note?: string;
}) {
  const offline = engine.phase === "offline";
  const now = useNow(offline);
  if (engine.phase === "online") return null;
  const outage = engine.outage;
  // With --engine auto a restart is routine: a calm, neutral state with the facts, not a red alarm.
  if (isCalm(outage.kind)) {
    const title =
      outage.kind === "restarting"
        ? t("common.outage.restarting")
        : outage.kind === "paused"
          ? t("common.outage.paused")
          : t("common.outage.switching", {
              engine:
                outage.kind === "switching" && outage.port != null
                  ? `:${outage.port}`
                  : outage.kind === "switching"
                    ? outage.to
                    : "",
            });
    const facts =
      outage.kind === "restarting"
        ? [
            outage.wasUpS != null
              ? t("common.outage.wasUp", { up: uptimeText(outage.wasUpS) })
              : "",
            outage.usualS != null
              ? outage.usualS > outage.downS
                ? t("common.outage.backIn", {
                    s: elapsed(Math.max(1, outage.usualS - outage.downS)),
                  })
                : t("common.outage.longer", { usual: elapsed(outage.usualS) })
              : t("common.outage.waiting", { s: elapsed(outage.downS) }),
          ]
        : outage.kind === "paused"
          ? [t("common.outage.pausedWhy", { reason: outage.reason || "—" })]
          : [t("common.outage.following")];
    // One island capsule (the same YunUI StatusPill, padding and shadow as the status band's): the title and the age
    // of the data; the reason (often a long job name) stays in the tooltip and for screen readers.
    // a capsule holds a phrase, not a sentence: no closing full stop
    const short = (
      outage.kind === "restarting" ? facts.filter(Boolean).at(-1) : note
    )?.replace(/[。.]$/, "");
    const full = [...facts, note].filter(Boolean).join(t("common.sentenceGap"));
    return (
      <div
        role="status"
        data-testid="outage-calm"
        data-kind={outage.kind}
        title={full}
        className="!w-fit max-w-full self-end"
      >
        <StatusPill
          tone="neutral"
          dot
          label={
            <span className="inline-block whitespace-nowrap">
              <span className="text-foreground">{title}</span>
              {short ? (
                <span className="ml-1.5 tabular-nums text-muted-foreground">
                  {short}
                </span>
              ) : null}
              <span className="sr-only">{full}</span>
            </span>
          }
          className={ISLAND_CAPSULE}
        />
      </div>
    );
  }
  if (outage.kind === "down") {
    return (
      <div role="status" data-testid="outage-down">
        <Banner
          tone="warning"
          title={t("common.outage.downTitle", { s: elapsed(outage.downS) })}
          description={
            outage.engines.length
              ? t("common.outage.downEngines", {
                  engines: outage.engines
                    .map(
                      (e) =>
                        `:${e.port ?? e.url} ${e.state ?? t("common.outage.unknownState")}`,
                    )
                    .join(", "),
                })
              : t("common.outage.downNone")
          }
          actions={
            <>
              <Button
                size="sm"
                variant="secondary"
                onClick={() => void engine.refresh()}
              >
                <RefreshCw size={13} />
                {t("common.retry")}
              </Button>
              <Button size="sm" variant="ghost" onClick={configure}>
                {t("common.configure")}
              </Button>
            </>
          }
        />
      </div>
    );
  }
  const cause = offlineCause(engine.phase, engine.errorStatus);
  const description = [
    cause.hint,
    // A reachable gateway that answers with an error says what it said (a 502 / 504 is the console
    // process or a proxy saying the engine is not there: that is "offline", not an engine message).
    offline &&
    engine.errorStatus != null &&
    engine.errorStatus !== 502 &&
    engine.errorStatus !== 504 &&
    engine.error
      ? t("common.engineMessage", { message: engine.error })
      : "",
    engine.updatedAt
      ? t("common.lastOk", { time: clock(engine.updatedAt) })
      : "",
  ]
    .filter(Boolean)
    .join(t("common.sentenceGap"));
  const prompt = engine.phase === "unauthorized" && onToken;
  return (
    <div role="status">
      <Banner
        tone={engine.phase === "connecting" ? "neutral" : "warning"}
        title={cause.title}
        description={description}
        actions={
          <>
            {prompt && <TokenPrompt onToken={onToken} />}
            <Button
              size="sm"
              variant="secondary"
              onClick={() => void engine.refresh()}
            >
              <RefreshCw size={13} />
              {t("common.retry")}
            </Button>
            <Button size="sm" variant="ghost" onClick={configure}>
              {t("common.configure")}
            </Button>
          </>
        }
      />
    </div>
  );
}

/**
 * One line that always says the offline facts: since when, for how long, and when the next try is.
 * The banner's description is hidden on a phone, so this line is the one that is always there.
 */
export function OfflineLine({ engine }: { engine: Engine }) {
  const offline = engine.phase === "offline";
  const now = useNow(offline);
  if (!offline) return null;
  // A routine restart already says it in the calm banner.
  if (isCalm(engine.outage.kind)) return null;
  const since = engine.offlineSince ?? engine.updatedAt ?? now;
  const text = [
    t("common.offlineSince", {
      time: clock(since),
      t: elapsed(Math.max(0, (now - since) / 1000)),
    }),
    engine.nextRetryAt != null
      ? engine.nextRetryAt - now > 500
        ? t("common.retryIn", {
            s: Math.max(1, Math.ceil((engine.nextRetryAt - now) / 1000)),
          })
        : t("common.retryNow")
      : "",
  ]
    .filter(Boolean)
    .join(" ");
  return (
    <p
      className="card w-fit max-w-full px-3 py-1.5 text-xs font-medium text-warning"
      data-testid="offline-line"
      role="status"
    >
      {text}
    </p>
  );
}

/** 「資料停在 HH:MM」: shown over panels whose numbers are no longer being refreshed. */
export function StaleStamp({ engine }: { engine: Engine }) {
  if (engine.phase === "online" && engine.retrying)
    return (
      <p
        className="text-xs text-muted-foreground"
        data-testid="retry-stamp"
        role="status"
      >
        {t("common.retrying")}
      </p>
    );
  const text = staleText(engine);
  if (!text) return null;
  return (
    <p
      className="text-xs text-muted-foreground"
      data-testid="stale-stamp"
      role="status"
    >
      {text}
    </p>
  );
}

/** The words for numbers that stopped moving: paused / restarting say why, anything else says since when. */
export function staleText(engine: Engine): string | null {
  if (engine.phase !== "offline" || engine.updatedAt == null) return null;
  const kind = engine.outage.kind;
  return t(
    kind === "paused"
      ? "common.pausedAsOf"
      : kind === "restarting" || kind === "switching"
        ? "common.waitingAsOf"
        : "common.staleAt",
    { time: clockShort(engine.updatedAt) },
  );
}
/** A card with a Yunxin-style header: icon chip, title, description and a trailing action. */
export function SectionCard({
  icon: Icon,
  title,
  description,
  action,
  children,
  className,
  bodyClassName = "px-4 pb-4",
  ...props
}: {
  icon: LucideIcon;
  bodyClassName?: string;
  title: ReactNode;
  description?: ReactNode;
  action?: ReactNode;
  children?: ReactNode;
  className?: string;
} & Omit<HTMLAttributes<HTMLDivElement>, "title">) {
  return (
    <Card className={className} {...props}>
      <div className="flex flex-wrap items-center gap-3 px-4 pb-3 pt-4">
        <span
          aria-hidden="true"
          className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-(--bg-elevated) text-muted-foreground"
        >
          <Icon size={17} strokeWidth={1.75} />
        </span>
        <div className="min-w-40 flex-1">
          <h2 className="yunui-section-title truncate text-base font-semibold">
            {title}
          </h2>
          {description && (
            <p className="mt-0.5 text-xs text-muted-foreground">
              {description}
            </p>
          )}
        </div>
        {action}
      </div>
      <div className={bodyClassName}>{children}</div>
    </Card>
  );
}
export const supportsChat = (model: Pick<Model, "kind"> | undefined) =>
  !!model && /llm|vlm|batched|omni/i.test(model.kind);
// YunUI's ModelIcon and its developer table are loaded only when a page shows
// a model icon, so the shell does not ship them.
const LazyModelIcon = lazyPart(() => import("./LocalModelIcon"));
export function LocalModelIcon({
  id,
  size = 28,
}: {
  id: string;
  size?: number;
}) {
  return (
    <Suspense
      fallback={
        <span
          aria-hidden="true"
          className="inline-block shrink-0"
          style={{ width: size, height: size }}
        />
      }
    >
      <LazyModelIcon id={id} size={size} />
    </Suspense>
  );
}

/** One mapping for request phases to status dots. Red is reserved for errors. */
export const phaseDot = (phase: string): "online" | "away" | "neutral" =>
  phase === "decode"
    ? "online"
    : phase === "prefill" || phase === "starting"
      ? "away"
      : "neutral";

/** A label + value pair with tabular numerals: the console's basic readout. */
export function Readout({
  label,
  value,
  unit,
  hint,
}: {
  label: string;
  value: ReactNode;
  unit?: string;
  hint?: string;
}) {
  return (
    <div className="min-w-0">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="mt-1 truncate text-base font-semibold tabular-nums">
        {value}
        {unit && (
          <span className="ml-1 text-xs font-normal text-muted-foreground">
            {unit}
          </span>
        )}
      </p>
      <p className="mt-0.5 min-h-[1.125rem] truncate text-xs text-muted-foreground">
        {hint}
      </p>
    </div>
  );
}

/** Tracks a min-width media query (Tailwind `xl` is 1280px). */
export function useMinWidth(px: number) {
  const query = `(min-width: ${px}px)`;
  const [matches, setMatches] = useState(
    () => typeof matchMedia === "function" && matchMedia(query).matches,
  );
  useEffect(() => {
    const list = matchMedia(query);
    const update = () => setMatches(list.matches);
    update();
    list.addEventListener("change", update);
    return () => list.removeEventListener("change", update);
  }, [query]);
  return matches;
}

/** Model size in GB; the engine may not report it (null or 0), which is shown as unknown, never "0 GB". */
export function sizeGb(size: number | null | undefined): string {
  return size != null && Number.isFinite(size) && size > 0
    ? `${number(size)} GB`
    : "—";
}

/** A string kept in localStorage; storage failures fall back to the default. */
export function useStoredChoice<T extends string>(
  key: string,
  allowed: readonly T[],
  fallback: T,
) {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = localStorage.getItem(key);
      return allowed.includes(raw as T) ? (raw as T) : fallback;
    } catch {
      return fallback;
    }
  });
  const set = (next: T) => {
    setValue(next);
    try {
      localStorage.setItem(key, next);
    } catch {
      /* storage may be unavailable */
    }
  };
  return [value, set] as const;
}

/** A read-only mono field with a copy button; the copy outcome is announced, never assumed. */
export function CopyField({
  label,
  value,
  className,
}: {
  label: string;
  value: string;
  className?: string;
}) {
  const [state, setState] = useState<"idle" | "done" | "failed">("idle");
  async function copy() {
    try {
      await navigator.clipboard.writeText(value);
      setState("done");
    } catch {
      setState("failed");
    }
    setTimeout(() => setState("idle"), 2000);
  }
  return (
    <div className={className}>
      <label className="text-xs text-muted-foreground">
        {label}
        <div className="mt-1.5 flex items-center gap-2">
          <Input
            readOnly
            className="min-w-0 flex-1 font-mono text-sm"
            value={value}
            onFocus={(e) => e.currentTarget.select()}
          />
          <Button
            size="sm"
            variant="secondary"
            type="button"
            aria-label={t("common.copyLabel", { label })}
            onClick={() => void copy()}
          >
            {state === "done" ? <Check size={13} /> : <Copy size={13} />}
            {state === "done"
              ? t("common.copied")
              : state === "failed"
                ? t("common.copyFailed")
                : t("common.copy")}
          </Button>
        </div>
      </label>
    </div>
  );
}

/**
 * A feature the connected engine does not offer (older version, no access): one compact notice
 * at normal measure, never a giant empty container.
 */
export function UnavailableNotice({
  title,
  description,
  "data-testid": testId,
  toSettings,
}: {
  title: string;
  description: string;
  "data-testid"?: string;
  /** Add a link to the connection settings (the token lives there). */
  toSettings?: boolean;
}) {
  return (
    <Alert
      variant="neutral"
      title={title}
      data-testid={testId}
      className="max-w-3xl"
    >
      {description}
      {toSettings && (
        <a
          href="#/settings"
          className="mt-2 block w-fit text-sm font-medium underline underline-offset-4"
          data-testid="unavailable-to-settings"
        >
          {t("common.configure")}
        </a>
      )}
    </Alert>
  );
}

/**
 * A stat value with its unit: the unit sits right after the number, smaller and muted,
 * on the same baseline. A percent sign stays glued to the number at full size.
 * `text` may carry the unit itself ("344 ms"), the way the duration formatter prints it.
 */
export function StatValue({ text, unit }: { text: string; unit?: string }) {
  const m = unit ? null : /^(-?[\d.,]+)\s+(\S+)$/.exec(text);
  const value = m ? m[1] : text;
  const u = unit ?? m?.[2];
  // Tabular digits, no reserved width: the unit sits right after the number. The number and its unit
  // share one HugWidth box, so a changing digit count never opens a gap before the unit and a figure that
  // flickers around a digit boundary does not resize. No rolling digits: a live figure that rolls on every
  // sample reads as jumping (live numbers are paced readouts, see LiveNumber).
  const figure = <span className="tabular-nums">{value}</span>;
  if (!u || value === "—") return <HugWidth>{figure}</HugWidth>;
  if (u === "%") return <HugWidth>{figure}%</HugWidth>;
  return (
    <HugWidth>
      {figure}
      <span className="ml-1 text-xs font-normal text-muted-foreground">
        {u}
      </span>
    </HugWidth>
  );
}
