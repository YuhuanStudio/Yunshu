import type { ComponentProps } from "react";
import {
  Figure,
  GroupLabel,
  StatCard,
  SettingsGroup,
} from "@yuhuanowo/yunui/patterns";
import { AdminKeyButton } from "./AdminKeyButton";
import { cleanKey } from "./key-text.ts";
import { lazyPart } from "./lazy-page";
import { nameOf } from "./model-directory";
import {
  Alert,
  Button,
  Card,
  CardDescription,
  CardHeader,
  CardTitle,
  HugWidth,
  IconTile,
  Input,
  PasswordInput,
  Switch,
  Field,
  Picker,
  UnitValue,
} from "@yuhuanowo/yunui";
import { Check, Copy, type LucideIcon } from "lucide-react";
import {
  Suspense,
  useEffect,
  useState,
  type HTMLAttributes,
  type ReactNode,
  createContext,
  useContext,
} from "react";
import type { EngineStatus } from "./api";
import { t } from "./i18n/index.ts";
import type { useEngine } from "./useEngine";
export type Engine = ReturnType<typeof useEngine>;
export type Model = EngineStatus["models"][number] & {
  /** On the disk, not in the engine's list yet (local-models.ts): where it is, and what is wrong with its files. */
  disk?: { path: string; problem: string | null };
};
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
  dateOnly,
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
export function TokenPrompt({
  onToken,
}: {
  onToken: (token: string, remember: boolean) => void;
}) {
  const [token, setToken] = useState(""),
    [remember, setRemember] = useState(false);
  const submit = () => token.trim() && onToken(cleanKey(token), remember);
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
      <Field
        layout="check"
        label={t("common.unlock.remember")}
        className="w-auto"
      >
        <Switch checked={remember} onCheckedChange={setRemember} />
      </Field>
      <Button size="sm" type="submit" disabled={!token.trim()}>
        {t("common.unlock.submit")}
      </Button>
    </form>
  );
}

/** The status band's capsule box (YunUI StatusPill + this padding and shadow): every capsule on the island row uses it. */
// the outline is YunUI 0.2.21's, in the colour it had there (--island-line): a pill of 0.3.0 has none, and is lost over a page
export const ISLAND_CAPSULE =
  "relative border border-(--island-line) px-3 py-1.5 shadow-[0_6px_20px_-8px_rgb(0_0_0/0.35)]";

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
/** Inside the settings window a section is a quiet label over its card, as YunUI's SettingsGroup draws it. */
export const InSettings = createContext<boolean | "window">(false);
export function SectionCard({
  icon: Icon,
  title,
  description,
  action,
  children,
  className,
  bodyClassName = "px-4 pb-4",
  bare = false,
  ...props
}: {
  icon: LucideIcon;
  bodyClassName?: string;
  /** The content brings its own frames (a table): no card around it where the label stands outside. */
  bare?: boolean;
  title: ReactNode;
  description?: ReactNode;
  action?: ReactNode;
  children?: ReactNode;
  className?: string;
} & Omit<HTMLAttributes<HTMLDivElement>, "title">) {
  const grouped = useContext(InSettings);
  // in the settings window a section is YunUI's own group, as the others there are
  if (grouped === "window")
    return (
      <SettingsGroup
        className={className}
        title={title}
        action={
          action ??
          (description && (
            <span className="min-w-0 text-right text-xs text-muted-foreground">
              {description}
            </span>
          ))
        }
        footer={action ? description : undefined}
      >
        <div
          // the group has its own sides
          className={`${bodyClassName.replace(/\bp[xb]-\S+/g, "")} py-3 [&:empty]:hidden`}
          {...props}
        >
          {children}
        </div>
      </SettingsGroup>
    );
  if (grouped)
    return (
      <section className={className} {...props}>
        <GroupLabel
          as="h2"
          title={title}
          description={description}
          action={action}
        />
        {bare ? (
          children
        ) : (
          <Card className="py-3 has-[>div:empty]:hidden">
            <div className={bodyClassName}>{children}</div>
          </Card>
        )}
      </section>
    );
  return (
    <Card className={className} {...props}>
      <CardHeader className="flex-row flex-wrap items-center gap-3 space-y-0 pb-3">
        <IconTile>
          <Icon size={17} strokeWidth={1.75} />
        </IconTile>
        <div className="min-w-40 flex-1">
          <CardTitle className="truncate">{title}</CardTitle>
          {description && <CardDescription>{description}</CardDescription>}
        </div>
        {action}
      </CardHeader>
      <div className={bodyClassName}>{children}</div>
    </Card>
  );
}
export const supportsChat = (model: Pick<Model, "kind"> | undefined) =>
  !!model && /llm|vlm|batched|omni/i.test(model.kind);
/** A drafter or an encoder is part of another model: it is never loaded or picked on its own. */
export const runsAlone = (model: Pick<Model, "kind">) =>
  model.kind !== "drafter" && model.kind !== "encoder";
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
      <Figure label={label} value={value} unit={unit} />
      {/* one line kept, so a hint that arrives moves nothing */}
      <p className="mt-0.5 min-h-[1.125rem] truncate text-xs text-muted-foreground">
        {hint}
      </p>
    </div>
  );
}

/** One figure of a page: YunUI's stat card in its dense size, as tall as its neighbours. */
export const Tile = ({
  className = "",
  ...props
}: ComponentProps<typeof StatCard>) => (
  <StatCard compact wrapSubtext className={`h-full ${className}`} {...props} />
);
/** The figures of a page side by side, laid out by the page's own width. */
export const TileGrid = ({
  className = "@min-[42rem]/page:grid-cols-4",
  ...props
}: HTMLAttributes<HTMLDivElement>) => (
  <div className={`grid grid-cols-2 gap-2 ${className}`} {...props} />
);
/** A choice in a page's row of filters: YunUI's small picker. */
export function SmallSelect({
  value,
  options,
  onChange,
  className,
  placeholder,
  ...props
}: {
  value: string;
  options: { value: string; label: string }[];
  onChange: (value: string) => void;
  className?: string;
  placeholder?: string;
  disabled?: boolean;
  "aria-label"?: string;
}) {
  return (
    <Picker
      {...props}
      size="sm"
      searchable={false}
      className={className}
      value={value}
      options={options}
      labels={placeholder ? { placeholder } : undefined}
      onChange={onChange}
    />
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

/** True once the page's own column is that wide: the sidebar and a side panel take room that the window's width does not show. */
export function useRoom(px: number) {
  const [fits, setFits] = useState(() => innerWidth - 300 >= px);
  useEffect(() => {
    const page = document.querySelector("[data-page-wrap]");
    if (!page || typeof ResizeObserver === "undefined") return;
    const watch = new ResizeObserver(([e]) =>
      setFits(e.contentRect.width >= px),
    );
    watch.observe(page);
    return () => watch.disconnect();
  }, [px]);
  return fits;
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

/**
 * A feature the connected engine does not offer (older version, no access): one compact notice
 * as wide as what stands around it, never a giant empty container.
 */
export function UnavailableNotice({
  title,
  description,
  "data-testid": testId,
  toSettings,
  adminKey,
}: {
  title: string;
  description: string;
  "data-testid"?: string;
  /** Add a link to the connection settings (the token lives there). */
  toSettings?: boolean;
  /** The server address: add the button that takes an admin key (the panel needs admin rights to read). */
  adminKey?: string;
}) {
  return (
    <Alert
      variant="neutral"
      title={title}
      data-testid={testId}
      actions={
        adminKey !== undefined || toSettings ? (
          <>
            {adminKey !== undefined && <AdminKeyButton baseUrl={adminKey} />}
            {toSettings && (
              <Button size="sm" variant="secondary" asChild>
                <a href="#/settings" data-testid="unavailable-to-settings">
                  {t("common.configure")}
                </a>
              </Button>
            )}
          </>
        ) : undefined
      }
    >
      {description}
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
      <UnitValue value={figure} unit={u} />
    </HugWidth>
  );
}
