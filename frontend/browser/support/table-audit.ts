/** Runs in the page: for every table, the cells of each row must not overlap, hold their content, and stay inside the table's scroll card. */
export const AUDIT = () => {
  const out: string[] = [];
  const tables = [
    ...document.querySelectorAll<HTMLTableElement>("table"),
  ].filter((t) => t.offsetWidth > 0);
  for (const table of tables) {
    const where = `${location.hash} table[${table.className.slice(0, 24)}]`;
    const holder = (table.closest("[class*=overflow-x]") ??
      table.parentElement!) as HTMLElement;
    const hb = holder.getBoundingClientRect();
    if (table.getBoundingClientRect().width > holder.clientWidth + 1)
      out.push(
        `${where}: table ${table.getBoundingClientRect().width} wider than its card ${holder.clientWidth}`,
      );
    for (const tr of table.querySelectorAll<HTMLTableRowElement>("tbody tr")) {
      const cells = [...tr.children].filter(
        (c) => (c as HTMLElement).offsetWidth > 0,
      ) as HTMLElement[];
      if (cells.length < 2) continue;
      for (let i = 0; i + 1 < cells.length; i++) {
        const a = cells[i].getBoundingClientRect(),
          b = cells[i + 1].getBoundingClientRect();
        // side by side and crossing: a stacked card row (one cell under another) is not an overlap
        if (
          a.right > b.left + 0.5 &&
          a.bottom > b.top + 0.5 &&
          b.bottom > a.top + 0.5
        )
          out.push(`${where}: cell ${i} overlaps ${i + 1}`);
      }
      for (const [i, c] of cells.entries()) {
        const cb = c.getBoundingClientRect();
        for (const el of c.querySelectorAll<HTMLElement>("*")) {
          const r = el.getBoundingClientRect();
          if (
            r.width === 0 ||
            el.closest(
              "[hidden],[aria-hidden=true],.sr-only,[role=progressbar]",
            )
          )
            continue;
          // text clipped on purpose (truncate) stays inside its own box; the box itself must be inside the cell
          if (r.right > cb.right + 1 || r.left < cb.left - 1)
            out.push(
              `${where}: cell ${i} content <${el.tagName.toLowerCase()}> leaves the cell [${String(el.className).slice(0, 50)}|${(el.textContent ?? "").slice(0, 20)}] (${Math.round(r.left)}-${Math.round(r.right)} vs ${Math.round(cb.left)}-${Math.round(cb.right)})`,
            );
        }
      }
      const last = cells[cells.length - 1].getBoundingClientRect();
      if (last.right > hb.right + 0.5)
        out.push(
          `${where}: last cell ends ${Math.round(last.right)} past the card ${Math.round(hb.right)}`,
        );
    }
  }
  return { out: [...new Set(out)].slice(0, 12), tables: tables.length };
};
