import type { Page } from "@playwright/test";

/** Per row: how far each cell's visible text and icons (a hanging secondary excluded) sit from the row's centre line. */
export async function centreOffsets(
  page: Page,
  target: { rows: string; cells: string },
) {
  return await page.evaluate(
    ({ rows, cells }) => {
      const off: { row: number; cell: string; off: number }[] = [];
      let seen = 0;
      document.querySelectorAll(rows).forEach((tr, ri) => {
        const r = tr.getBoundingClientRect();
        if (r.height === 0 || getComputedStyle(tr).visibility === "hidden")
          return;
        const mid = r.top + r.height / 2;
        tr.querySelectorAll(cells).forEach((td) => {
          if (getComputedStyle(td).display === "none") return;
          const rects: DOMRect[] = [];
          const walk = document.createTreeWalker(
            td,
            NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT,
          );
          for (let n = walk.nextNode(); n; n = walk.nextNode()) {
            // a hanging secondary (absolute, under the figure) is not on the centre line by design
            let hung = false;
            for (
              let e: Element | null =
                n.nodeType === Node.TEXT_NODE
                  ? n.parentElement
                  : (n as Element);
              e && e !== td;
              e = e.parentElement
            )
              if (getComputedStyle(e).position === "absolute") hung = true;
            if (hung) {
              // a hanging secondary must still sit inside its row (not on the divider or in the next row)
              if (n.nodeType === Node.TEXT_NODE && n.textContent!.trim()) {
                const range = document.createRange();
                range.selectNodeContents(n);
                const q = range.getBoundingClientRect();
                if (q.height > 0 && q.bottom > r.bottom + 0.5)
                  off.push({
                    row: ri,
                    cell: "hanging: " + n.textContent!.trim().slice(0, 18),
                    off: Math.round((q.bottom - r.bottom) * 10) / 10,
                  });
              }
              continue;
            }
            if (n.nodeType === Node.TEXT_NODE) {
              if (!n.textContent!.trim()) continue;
              const range = document.createRange();
              range.selectNodeContents(n);
              // text clipped by a box (a line-clamped description: the lines past the clamp) is not visible, so it is not on any line
              let clip: DOMRect | null = null;
              for (
                let e: Element | null = n.parentElement;
                e && e !== td && !clip;
                e = e.parentElement
              )
                if (["hidden", "clip"].includes(getComputedStyle(e).overflowY))
                  clip = e.getBoundingClientRect();
              rects.push(
                ...[...range.getClientRects()].filter(
                  (q) =>
                    !clip ||
                    (q.top >= clip.top - 1 && q.bottom <= clip.bottom + 1),
                ),
              );
            } else if ((n as Element).matches("svg, img"))
              rects.push((n as Element).getBoundingClientRect());
          }
          const vis = rects.filter((q) => q.height > 0 && q.width > 0);
          if (!vis.length) return;
          seen++;
          const top = Math.min(...vis.map((q) => q.top));
          const bottom = Math.max(...vis.map((q) => q.bottom));
          const d = Math.abs((top + bottom) / 2 - mid);
          if (d > 1.5)
            off.push({
              row: ri,
              cell: td.textContent!.trim().slice(0, 24),
              off: Math.round(d * 10) / 10,
            });
        });
      });
      return { off, seen };
    },
    { rows: target.rows, cells: target.cells },
  );
}
