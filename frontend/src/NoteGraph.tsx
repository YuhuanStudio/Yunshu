import { useEffect, useRef, useState, type ReactNode } from "react";
import { ContextMenu, StateMessage } from "@yuhuanowo/yunui";
import { Waypoints } from "lucide-react";
import { t } from "./i18n/index.ts";
import { noteName } from "./noteActions.ts";
import { layoutGraph } from "./noteLayout.ts";
import { noteEdges, type Note } from "./noteStore.ts";

/** The links between notes as a picture; every dot is a button that opens its note. */
export function NoteGraph({
  notes,
  active,
  onOpen,
  alone,
  menu,
}: {
  notes: readonly Note[];
  active: string | null;
  onOpen: (id: string) => void;
  /** What to say when nothing is linked. */
  alone?: string;
  /** The rows of a dot's menu, on the other button. */
  menu: (note: Note) => ReactNode;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [hover, setHover] = useState<string | null>(null);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const seen = new ResizeObserver(([entry]) => {
      const { width, height } = entry!.contentRect;
      setSize({ width: Math.round(width), height: Math.round(height) });
    });
    seen.observe(el);
    return () => seen.disconnect();
  }, [notes.length === 0]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!notes.length)
    return (
      <div className="flex min-h-0 flex-1 items-center justify-center">
        <StateMessage
          size="panel"
          icon={<Waypoints />}
          title={t("work.notes.graphEmpty")}
          description={t("work.notes.graphHelp")}
        />
      </div>
    );
  const edges = noteEdges(notes);
  const at = layoutGraph(
    notes.map((n) => n.id),
    edges,
    size.width,
    size.height,
  );
  const focus = hover ?? active;
  const near = new Set(
    edges.flatMap(([a, b]) => (a === focus ? [b] : b === focus ? [a] : [])),
  );
  const room = size.width < 320 ? 8 : 16;
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div ref={box} className="relative min-h-0 flex-1 overflow-hidden">
        {size.width > 0 && (
          <svg
            className="absolute inset-0"
            width={size.width}
            height={size.height}
            role="group"
            aria-label={t("work.notes.viewGraph")}
            data-testid="note-graph"
          >
            {edges.map(([a, b]) => {
              const from = at.get(a)!,
                to = at.get(b)!;
              const lit = a === focus || b === focus;
              return (
                <line
                  key={`${a}-${b}`}
                  x1={from.x}
                  y1={from.y}
                  x2={to.x}
                  y2={to.y}
                  stroke={lit ? "var(--accent)" : "var(--border-subtle)"}
                  strokeWidth={lit ? 2 : 1.5}
                />
              );
            })}
            {notes.map((n) => {
              const p = at.get(n.id)!;
              const name = noteName(n);
              const links = edges.filter((e) => e.includes(n.id)).length;
              return (
                <ContextMenu key={n.id} menu={menu(n)}>
                  <g
                    role="button"
                    tabIndex={0}
                    aria-label={t("notes.graphNode", { name, count: links })}
                    aria-current={n.id === active || undefined}
                    className="group cursor-pointer outline-none"
                    onClick={() => onOpen(n.id)}
                    onKeyDown={(e) => {
                      if (e.key !== "Enter" && e.key !== " ") return;
                      e.preventDefault();
                      onOpen(n.id);
                    }}
                    onPointerEnter={() => setHover(n.id)}
                    onPointerLeave={() => setHover(null)}
                    onFocus={() => setHover(n.id)}
                    onBlur={() => setHover(null)}
                  >
                    <circle cx={p.x} cy={p.y} r={14} fill="transparent" />
                    <circle
                      cx={p.x}
                      cy={p.y}
                      r={n.id === active ? 7 : 5}
                      fill={
                        n.id === active
                          ? "var(--text-primary)"
                          : near.has(n.id) || n.id === hover
                            ? "var(--accent)"
                            : "var(--text-muted, var(--color-muted-foreground))"
                      }
                      className="stroke-transparent stroke-2 group-focus-visible:stroke-(--accent)"
                    />
                    <text
                      x={p.x}
                      y={p.y + 20}
                      textAnchor="middle"
                      paintOrder="stroke"
                      stroke="var(--color-background)"
                      strokeWidth={4}
                      className={`text-xs ${n.id === active ? "fill-foreground font-medium" : "fill-muted-foreground"}`}
                    >
                      {name.length > room
                        ? `${name.slice(0, room - 1)}…`
                        : name}
                      <title>{name}</title>
                    </text>
                  </g>
                </ContextMenu>
              );
            })}
          </svg>
        )}
      </div>
      {!edges.length && (
        <p className="px-4 pb-3 text-center text-xs text-muted-foreground">
          {alone ?? t("work.notes.graphHelp")}
        </p>
      )}
    </div>
  );
}
