/**
 * Where a build comes from, read from `GET /v1/yunshu/models/{id}/hub`: what the Hugging Face Hub knows of
 * the folder on the engine's Mac. Only what the server states; null and empty where it says nothing.
 */

const HUB = "https://huggingface.co";

const rec = (v: unknown): Record<string, unknown> =>
  v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : {};
const str = (v: unknown): string | null =>
  typeof v === "string" && v ? v : null;
const strs = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];

export interface HubRepo {
  repo: string;
  author: string | null;
  url: string;
  /** Epoch ms the repository was created. */
  created: number | null;
  license: string | null;
  licenseUrl: string | null;
  languages: string[];
  parameters: number | null;
  description: string | null;
}

export interface HubFacts {
  /** The repository with exactly these files; null when none has them. */
  repository: HubRepo | null;
  build: {
    kind: "quantized" | "converted";
    by: string | null;
    date: number | null;
    method: string | null;
    tool: { name: string; version: string | null } | null;
  } | null;
  finetunedFrom: string[];
  upstream: HubRepo;
}

const REPO = /^[\w.-]+\/[\w.-]+$/;
export const hubUrl = (repo: string): string | null =>
  REPO.test(repo) ? `${HUB}/${repo}` : null;

/** A card's licence link: a web address, or a file of the repository. Never another scheme. */
function licenseUrl(link: string | null, repo: string): string | null {
  if (!link) return null;
  try {
    const url = new URL(link, `${HUB}/${repo}/blob/main/`);
    return url.protocol === "https:" ? url.href : null;
  } catch {
    return null;
  }
}

const time = (v: unknown): number | null => {
  const ms = Date.parse(str(v) ?? "");
  return Number.isNaN(ms) ? null : ms;
};

function repository(v: unknown): HubRepo | null {
  const r = rec(v);
  const repo = str(r.repo);
  const url = repo ? hubUrl(repo) : null;
  if (!repo || !url) return null;
  return {
    repo,
    author: str(r.author),
    url,
    created: time(r.created),
    license: str(r.license),
    licenseUrl: licenseUrl(str(r.license_link), repo),
    languages: strs(r.languages),
    parameters: typeof r.parameters === "number" ? r.parameters : null,
    description: str(r.description),
  };
}

export function parseHubFacts(body: unknown): HubFacts | null {
  const r = rec(body);
  const upstream = repository(r.upstream);
  if (r.known !== true || !upstream) return null;
  const b = r.build ? rec(r.build) : null;
  const tool = rec(b?.tool);
  const name = str(tool.name);
  return {
    upstream,
    repository: repository(r.repository),
    build:
      b && (b.kind === "quantized" || b.kind === "converted")
        ? {
            kind: b.kind,
            by: str(b.by),
            date: time(b.date),
            method: str(b.method),
            tool: name ? { name, version: str(tool.version) } : null,
          }
        : null,
    finetunedFrom: strs(r.finetuned_from).filter((x) => REPO.test(x)),
  };
}

/**
 * The Hub's parameter count beside the page's own: not said twice when they agree within 5 %, and said to hold the
 * lookup tables when that is what makes it larger.
 */
export function hubParameters(
  hub: number | null,
  local: number | null,
  lookupTables: boolean,
): { count: number; withTables: boolean } | null {
  if (hub == null) return null;
  if (local != null && Math.abs(hub - local) <= local * 0.05) return null;
  return {
    count: hub,
    withTables: lookupTables && local != null && hub > local,
  };
}

/** Whether `text` is the introduction of a model other than the folder's own repository. */
export function originalsIntroduction(
  facts: HubFacts | null,
  text: string,
): string | null {
  return facts &&
    facts.upstream.description === text &&
    facts.upstream.repo !== facts.repository?.repo
    ? facts.upstream.repo
    : null;
}
