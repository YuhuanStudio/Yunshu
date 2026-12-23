// One hash of everything the console is built from. The console process computes the same from a
// source checkout (yunshu_console/source_hash.py) to say that the served build is behind it.
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

export const SOURCES = ["index.html", "src", "docs"];

function files(root, rel, out) {
  const path = join(root, rel);
  let stat;
  try {
    stat = statSync(path);
  } catch {
    return out;
  }
  if (!stat.isDirectory()) out.push(rel);
  else
    for (const name of readdirSync(path))
      if (!name.startsWith(".")) files(root, `${rel}/${name}`, out);
  return out;
}

export function sourceHash(root) {
  const hash = createHash("sha1");
  const all = SOURCES.flatMap((rel) => files(root, rel, []));
  for (const rel of all.sort()) {
    hash.update(`${rel}\0`);
    hash.update(readFileSync(join(root, rel)));
    hash.update("\0");
  }
  return hash.digest("hex");
}
