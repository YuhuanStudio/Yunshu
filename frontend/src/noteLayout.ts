export interface Point {
  x: number;
  y: number;
}

/**
 * A small force layout: linked notes pull together, all push apart. It starts on a circle and
 * runs a fixed number of steps, so the same notes always give the same picture.
 */
export function layoutGraph(
  ids: readonly string[],
  edges: readonly (readonly [string, string])[],
  width: number,
  height: number,
): Map<string, Point> {
  const n = ids.length;
  const points = ids.map((_, i) => {
    const a = (i / n) * Math.PI * 2 - Math.PI / 2;
    return { x: Math.cos(a), y: Math.sin(a) };
  });
  const index = new Map(ids.map((id, i) => [id, i]));
  const ideal = 1.6 / Math.sqrt(n || 1);
  const steps = n > 150 ? 60 : 200;
  for (let step = 0; step < steps; step++) {
    const move = points.map((p) => ({ x: -p.x * 0.3, y: -p.y * 0.3 }));
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        const dx = points[i]!.x - points[j]!.x,
          dy = points[i]!.y - points[j]!.y;
        const d2 = Math.max(dx * dx + dy * dy, 0.001);
        const f = (ideal * ideal) / d2;
        move[i]!.x += dx * f;
        move[i]!.y += dy * f;
        move[j]!.x -= dx * f;
        move[j]!.y -= dy * f;
      }
    for (const [a, b] of edges) {
      const i = index.get(a)!,
        j = index.get(b)!;
      const dx = points[i]!.x - points[j]!.x,
        dy = points[i]!.y - points[j]!.y;
      const f = (Math.hypot(dx, dy) / ideal) * 0.2;
      move[i]!.x -= dx * f;
      move[i]!.y -= dy * f;
      move[j]!.x += dx * f;
      move[j]!.y += dy * f;
    }
    const limit = 0.1 * (1 - step / steps) + 0.002;
    points.forEach((p, i) => {
      const m = move[i]!;
      const len = Math.hypot(m.x, m.y) || 1;
      const k = Math.min(len, limit) / len;
      p.x += m.x * k;
      p.y += m.y * k;
    });
  }
  // fit the picture to the room, with space for names at the sides and below
  const xs = points.map((p) => p.x),
    ys = points.map((p) => p.y);
  const span = (v: number[], from: number, to: number) => {
    const min = Math.min(...v),
      max = Math.max(...v);
    return (x: number) =>
      max - min < 1e-6
        ? (from + to) / 2
        : from + ((x - min) / (max - min)) * (to - from);
  };
  // a few notes are not flung to the corners of a wide room
  const spread = Math.min(1, 0.45 + n * 0.08);
  const padX = Math.max(56, (width * (1 - spread)) / 2),
    padY = Math.max(32, (height * (1 - spread)) / 2);
  const fx = span(xs, padX, width - padX),
    fy = span(ys, padY, height - padY - 16);
  return new Map(
    ids.map((id, i) => [id, { x: fx(points[i]!.x), y: fy(points[i]!.y) }]),
  );
}

/** The note and those within `distance` links of it, links counting either way. */
export function neighbourhood(
  start: string,
  edges: readonly (readonly [string, string])[],
  distance: number,
): Set<string> {
  const seen = new Set([start]);
  let edge = [start];
  for (let step = 0; step < distance && edge.length; step++) {
    const next: string[] = [];
    for (const [a, b] of edges)
      for (const [from, to] of [
        [a, b],
        [b, a],
      ] as const)
        if (edge.includes(from) && !seen.has(to)) {
          seen.add(to);
          next.push(to);
        }
    edge = next;
  }
  return seen;
}
