import { useEffect, useMemo, useRef, useState } from "react";
import {
  Button,
  HeldText,
  StatusIndicator,
} from "@yuhuanowo/yunui";
import {
  StatusIsland,
  StatusPill,
  StatusPillBar,
} from "@yuhuanowo/yunui/patterns";
import type { Connection } from "./api";
import { ISLAND_CAPSULE, useMinWidth, type Engine } from "./ui";
import { footerPills, gpuBusyFraction, type FooterPill } from "./footer-status";
import { t } from "./i18n/index.ts";
import { useSignals } from "./signals";
import { idleDetail, liveDot, livePill, phaseLabels } from "./engineView";
import type { IslandDot } from "./StatusIslandContent";

type IslandContentComponent =
  typeof import("./StatusIslandContent").StatusIslandContent;

import { LiveNumber } from "./LiveNumber";
import { useHostTelemetry } from "./host-hook";

/** Width in em of the widest phase word of the current language (CJK counts 1 em, Latin 0.62 em, semibold). */
function phaseWordWidthEm(): number {
  const words = [
    ...Object.values(phaseLabels),
    t("shell.engine.phase.starting"),
    t("shell.engine.live.loading"),
    t("shell.engine.live.connecting"),
    t("shell.engine.live.offline"),
    t("shell.engine.live.paused"),
    t("shell.engine.live.restarting"),
    t("shell.engine.live.switching"),
    t("shell.engine.live.unauthorized"),
  ];
  const width = (w: string) =>
    [...w].reduce((n, c) => n + (c.charCodeAt(0) > 0x2e80 ? 1 : 0.62), 0);
  return Math.ceil(Math.max(...words.map(width)) * 10) / 10;
}

const TONE_COLOR: Record<FooterPill["tone"], string> = {
  neutral: "var(--text-primary)",
  success: "var(--success)",
  warning: "var(--warning)",
  danger: "var(--error)",
};

/**
 * A pill's text: the label, then the value in YunUI's StatusPill value style (mono, medium, tabular;
 * the pill's own value slot cannot share a box with a label that changes, YunUI change proposed: a
 * `hug` prop on StatusPill). The pill is as wide as its text. Every number holds its own width
 * (HeldText, LiveNumber), so a digit count flickering at a boundary moves the pill by one digit,
 * never by the room of a whole sentence, and nothing animates its width.
 */
function PillText({ pill: p }: { pill: FooterPill }) {
  const value = p.tween ? (
    <>
      <LiveNumber value={p.tween.value} digits={p.tween.digits} />
      {p.tween.suffix}
    </>
  ) : p.value != null && p.value !== "" ? (
    p.plain ? (
      p.value
    ) : (
      <HeldText text={p.value} />
    )
  ) : null;
  // a model name is the one part with no bound: it is cut, so the band stays one row
  const cut = p.plain ? "max-w-56 truncate align-bottom" : "";
  return (
    <span className="inline-block whitespace-nowrap">
      {p.label}
      {value != null ? (
        <span
          className={`ml-1.5 inline-block font-mono font-medium tabular-nums ${cut}`}
          style={{ color: TONE_COLOR[p.tone] }}
        >
          {value}
        </span>
      ) : null}
    </span>
  );
}

/**
 * The status band: engine, what it does now, the machine. Current state only.
 * At phone width it is one row (dot and the current phase) that opens a sheet
 * with every pill, so it never wraps into a third of the screen.
 */
/** Readings the band drops first when the window is too narrow to hold them on one row. */
const NARROW_HIDES: Record<string, string> = {
  gpu: "max-[1439px]:hidden",
  swap: "max-[1439px]:hidden",
  load: "max-[1199px]:hidden",
};
export function FooterStatus({
  engine,
  connection,
}: {
  engine: Engine;
  connection: Connection;
}) {
  const online = engine.phase === "online";
  const { ledger } = useSignals();
  const wide = useMinWidth(640);
  // The island's content is its own chunk (the meter, sparkline and host card), fetched as soon as the footer mounts so the card opens with
  // its content already rendered: the clip then reveals content, never an empty box that fills in.
  const [IslandContent, setIslandContent] =
    useState<IslandContentComponent | null>(null);
  useEffect(() => {
    let live = true;
    void import("./StatusIslandContent").then(
      (m) => live && setIslandContent(() => m.StatusIslandContent),
    );
    return () => {
      live = false;
    };
  }, []);
  const [open, setOpen] = useState(false);
  const anchorRef = useRef<HTMLElement | null>(null);
  const host = useHostTelemetry(connection, online && open);
  const history = engine.history;
  const gpuBusy = useMemo(() => {
    const latest = history.at(-1);
    if (!latest) return null;
    // Compare with the sample about 9 s earlier (three polls) to smooth single ticks.
    const earlier =
      [...history].reverse().find((p) => latest.at - p.at >= 8_000) ??
      history.at(-2);
    return earlier && earlier !== latest
      ? gpuBusyFraction(earlier.status, latest.status)
      : null;
  }, [history]);
  const pills = footerPills({
    phase: engine.phase,
    errorStatus: engine.errorStatus,
    status: engine.status,
    gpuBusy: online ? gpuBusy : null,
    ledger: online ? ledger : null,
    calm:
      engine.outage.kind === "restarting" ||
      engine.outage.kind === "switching" ||
      engine.outage.kind === "paused"
        ? engine.outage.kind
        : undefined,
  });
  const lead = pills[0];
  const dot: IslandDot =
    lead.tone === "success"
      ? engine.status?.models.some((m) => m.loading)
        ? "away"
        : "online"
      : lead.tone === "danger"
        ? "offline"
        : lead.tone === "warning"
          ? "away"
          : "neutral";
  const pill = useRef<HTMLButtonElement | null>(null);
  const bar = useRef<HTMLDivElement | null>(null);
  const toggle = () => {
    anchorRef.current = pill.current;
    setOpen((v) => !v);
  };
  // Which capsule the card grew from. Pressing another one while it is open carries the card there
  // (motion="morph"); the bar is the group of triggers, so that press is not an outside press.
  const [openKey, setOpenKey] = useState<string | null>(null);
  const close = () => setOpen(false);
  const openFrom = (key: string, el: HTMLElement) => {
    anchorRef.current = el;
    if (open && openKey === key) return setOpen(false);
    setOpenKey(key);
    setOpen(true);
  };
  const island = (
    <StatusIsland
      open={open}
      onClose={close}
      anchorRef={anchorRef}
      anchorGroupRef={bar}
      motion="morph"
      label={t("shell.footer.sheetTitle")}
    >
      {IslandContent && (
        <div
          key={openKey ?? ""}
          className="flex flex-col gap-2"
        >
          <IslandContent
            engine={engine}
            connection={connection}
            ledger={online ? ledger : null}
            host={host}
            dot={dot}
            now={Date.now()}
            focus={wide ? openKey : null}
            onNavigate={() => setOpen(false)}
          />
        </div>
      )}
    </StatusIsland>
  );
  // The pill sits in the top bar, right side, in the title pill's style; the card grows out of it.
  const wasOpen = useRef(false);
  useEffect(() => {
    if (wasOpen.current && !open) pill.current?.focus({ preventScroll: true });
    wasOpen.current = open;
  }, [open]);
  if (wide)
    return (
      <>
        <div ref={bar} className="w-fit max-w-full px-4 pb-3 lg:px-6">
          {/* Islands, like the iPhone's Dynamic Island: each reading is its own capsule floating over the
              page (no band behind them), its width following its content. Each capsule is its own trigger and the
              card grows out of the capsule that was tapped. */}
          <StatusPillBar
            ariaLabel={t("shell.footer.ariaLabel")}
            // one row always: the page reserves one row under itself, so a second would cover its text
            className="flex-nowrap gap-2 px-0 pb-0 pt-0"
          >
            {pills.map((p, i) => (
              <StatusPill
                key={p.key}
                // each reading is a capsule of its own (YunUI's row draws them as one line of words): the capsule is
                // the button the island grows from, and it floats over the page's text
                flat={false}
                label={
                  <>
                    <PillText pill={p} />
                    <Button
                      variant="ghost"
                      data-island-capsule=""
                      aria-haspopup="dialog"
                      aria-expanded={open && openKey === p.key}
                      aria-label={`${t("shell.island.trigger")}: ${p.label}`}
                      data-testid={
                        i === 0 ? "footer-trigger" : `footer-trigger-${p.key}`
                      }
                      className="absolute inset-0 h-auto min-h-0 w-auto rounded-full border-transparent bg-transparent p-0 hover:bg-foreground/[0.04]"
                      onClick={(e: React.MouseEvent<HTMLButtonElement>) =>
                        openFrom(p.key, e.currentTarget)
                      }
                    />
                  </>
                }
                help={p.help}
                tone={p.tone}
                dot={p.dot}
                className={`${NARROW_HIDES[p.key] ?? ""} ${ISLAND_CAPSULE} transition-[translate,box-shadow] duration-(--dur-fast) ease-(--ease-standard) hover:-translate-y-px hover:shadow-[0_10px_24px_-8px_rgb(0_0_0/0.4)] ${open && openKey === p.key ? "-translate-y-px" : ""}`}
              />
            ))}
          </StatusPillBar>
        </div>
        {island}
      </>
    );
  // The collapsed pill leads with the ENGINE state (same tone as the first pill
  // of the band), then the phase as secondary text: 「運作中 · 閒置」.
  const live = livePill(engine.phase, engine.status, engine.outage.kind);
  // Narrow collapsed pill: the idle detail is the short form ("last 254 tok/s · 5s"), never cut off mid-word.
  const idleShort =
    online && engine.status && live.phase === phaseLabels.idle
      ? idleDetail(engine.status, Date.now(), true)
      : null;
  const detail = online ? (idleShort ?? live.detail) : "";
  return (
    <>
      <Button
        variant="ghost"
        ref={pill}
        data-island-capsule=""
        className="card bar-pill min-w-0 max-w-full gap-2 rounded-full px-3 py-0 text-sm"
        aria-haspopup="dialog"
        aria-expanded={open}
        data-testid="footer-compact"
        onClick={toggle}
      >
        <StatusIndicator status={liveDot(live.tone)} />
        {/* As wide as the widest phase word of this language, so a phase change does not resize the pill;
            every number in the detail holds its own width (HeldText), like the desktop pill. */}
        <span
          className="shrink-0 text-left font-semibold text-foreground"
          style={{ minWidth: `${phaseWordWidthEm()}em` }}
        >
          {live.phase}
        </span>
        <span className="min-w-0 truncate tabular-nums text-muted-foreground">
          <HeldText text={detail} />
        </span>
      </Button>
      {island}
    </>
  );
}
