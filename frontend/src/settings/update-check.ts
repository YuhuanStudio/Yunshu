/** Is there a newer release? Asked only when the person presses the button, and it sends nothing about them. */

export type UpdateResult =
  | { kind: "current"; latest: string }
  | { kind: "newer"; latest: string; url: string }
  | { kind: "none" }
  | { kind: "failed" };

const VERSION =
  /^v?(\d+(?:\.\d+)*)(?:[-.]?([0-9A-Za-z][0-9A-Za-z.-]*))?(?:\+.*)?$/;

const compareParts = (a: string[], b: string[]) => {
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    const x = a[i] ?? "0",
      y = b[i] ?? "0";
    const nx = /^\d+$/.test(x),
      ny = /^\d+$/.test(y);
    const d = nx && ny ? Number(x) - Number(y) : x.localeCompare(y);
    if (d) return Math.sign(d);
  }
  return 0;
};

/** -1, 0 or 1; `null` when either is not a version. A pre-release is older than its release. */
export function compareVersions(a: string, b: string): number | null {
  const x = VERSION.exec(a.trim()),
    y = VERSION.exec(b.trim());
  if (!x || !y) return null;
  const main = compareParts(x[1]!.split("."), y[1]!.split("."));
  if (main) return main;
  const pre = (v?: string) => v?.match(/\d+|[A-Za-z]+/g) ?? null;
  const p = pre(x[2]),
    q = pre(y[2]);
  if (!p || !q) return p ? -1 : q ? 1 : 0;
  return compareParts(p, q);
}

export async function checkUpdate(
  repo: string,
  version: string,
  fetcher: typeof fetch = fetch,
): Promise<UpdateResult> {
  const api = repo.replace("//github.com/", "//api.github.com/repos/");
  try {
    const res = await fetcher(`${api}/releases/latest`, {
      credentials: "omit",
      referrerPolicy: "no-referrer",
      cache: "no-store",
      headers: { Accept: "application/vnd.github+json" },
    });
    if (res.status === 404) return { kind: "none" };
    if (!res.ok) return { kind: "failed" };
    const body = (await res.json()) as { tag_name?: unknown };
    if (typeof body.tag_name !== "string") return { kind: "failed" };
    const order = compareVersions(body.tag_name, version);
    if (order === null) return { kind: "failed" };
    const latest = body.tag_name.replace(/^v/, "");
    return order > 0
      ? {
          kind: "newer",
          latest,
          // built here, so a reply cannot choose where the link goes
          url: `${repo}/releases/tag/${encodeURIComponent(body.tag_name)}`,
        }
      : { kind: "current", latest };
  } catch {
    return { kind: "failed" };
  }
}
