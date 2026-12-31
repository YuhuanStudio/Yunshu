import assert from "node:assert/strict";
import test from "node:test";
import { deflateRawSync, crc32 } from "node:zlib";
import { cleanTitle } from "../src/chat-title.ts";
import {
  ArchiveError,
  ARCHIVE_LIMITS,
  skillTexts,
} from "../src/settings/skill-archive.ts";
import { checkUpdate, compareVersions } from "../src/settings/update-check.ts";

type Entry = {
  name: string;
  data: string | Buffer;
  method?: 0 | 8 | 12;
  flags?: number;
  claimed?: number;
};

/** A real ZIP: local headers, central directory, end record. */
function zip(entries: Entry[]): ArrayBuffer {
  const parts: Buffer[] = [],
    central: Buffer[] = [];
  let at = 0;
  for (const e of entries) {
    const raw = Buffer.from(e.data),
      method = e.method ?? 8,
      packed = method === 8 ? deflateRawSync(raw) : raw,
      name = Buffer.from(e.name);
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(name.length, 26);
    parts.push(local, name, packed);
    const c = Buffer.alloc(46);
    c.writeUInt32LE(0x02014b50, 0);
    c.writeUInt16LE(e.flags ?? 0, 8);
    c.writeUInt16LE(method, 10);
    c.writeUInt32LE(crc32(raw), 16);
    c.writeUInt32LE(packed.length, 20);
    c.writeUInt32LE(e.claimed ?? raw.length, 24);
    c.writeUInt16LE(name.length, 28);
    c.writeUInt32LE(at, 42);
    central.push(c, name);
    at += 30 + name.length + packed.length;
  }
  const dir = Buffer.concat(central),
    end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(entries.length, 8);
  end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(dir.length, 12);
  end.writeUInt32LE(at, 16);
  const all = Buffer.concat([...parts, dir, end]);
  return all.buffer.slice(
    all.byteOffset,
    all.byteOffset + all.byteLength,
  ) as ArrayBuffer;
}

const problem = (name: string) => (e: unknown) =>
  e instanceof ArchiveError && e.problem === name;

test("every SKILL.md of an archive is read, stored or deflated, and nothing else", async () => {
  const texts = await skillTexts(
    zip([
      { name: "a/SKILL.md", data: "first ".repeat(200) },
      { name: "b/SKILL.md", data: "第二個", method: 0 },
      { name: "b/script.py", data: "x", flags: 1 },
      { name: "__MACOSX/a/SKILL.md", data: "junk" },
    ]),
  );
  assert.deepEqual(texts, ["first ".repeat(200), "第二個"]);
});

test("a broken, encrypted, unknown or oversized archive is refused by name", async () => {
  await assert.rejects(
    skillTexts(new TextEncoder().encode("not a zip at all, no").buffer),
    problem("broken"),
  );
  const cut = zip([{ name: "SKILL.md", data: "hello" }]);
  await assert.rejects(
    skillTexts(cut.slice(0, cut.byteLength - 5)),
    problem("broken"),
  );
  await assert.rejects(
    skillTexts(zip([{ name: "SKILL.md", data: "x", flags: 1 }])),
    problem("encrypted"),
  );
  await assert.rejects(
    skillTexts(zip([{ name: "SKILL.md", data: "x", method: 12 }])),
    problem("method"),
  );
  // the size the directory claims is not believed: unpacking stops at the limit
  const bomb = Buffer.alloc(ARCHIVE_LIMITS.file + 1);
  await assert.rejects(
    skillTexts(zip([{ name: "SKILL.md", data: bomb, claimed: 5 }])),
    problem("tooBig"),
  );
  await assert.rejects(
    skillTexts(new ArrayBuffer(ARCHIVE_LIMITS.bytes + 1)),
    problem("tooBig"),
  );
  await assert.rejects(
    skillTexts(
      zip(
        Array.from({ length: 5 }, (_, i) => ({
          name: `${i}/SKILL.md`,
          data: Buffer.alloc(ARCHIVE_LIMITS.file),
        })),
      ),
    ),
    problem("tooBig"),
  );
});

test("versions compare by number, not by text", () => {
  assert.equal(compareVersions("0.1.10", "0.1.9"), 1);
  assert.equal(compareVersions("v1.2.0", "1.2"), 0);
  assert.equal(compareVersions("0.9.0", "0.10.0"), -1);
  assert.equal(compareVersions("1.0.0-rc.2", "1.0.0"), -1);
  assert.equal(compareVersions("1.0.0rc10", "1.0.0rc9"), 1);
  assert.equal(compareVersions("latest", "1.0.0"), null);
});

test("the update check sends nothing about the person and says what it found", async () => {
  let seen: [string, RequestInit] | undefined;
  const reply =
    (status: number, body: unknown) =>
    async (url: unknown, init?: RequestInit) => {
      seen = [String(url), init!];
      return new Response(JSON.stringify(body), { status });
    };
  const repo = "https://github.com/o/r";
  assert.deepEqual(
    await checkUpdate(repo, "0.1.9", reply(200, { tag_name: "v0.1.10" })),
    { kind: "newer", latest: "0.1.10", url: `${repo}/releases/tag/v0.1.10` },
  );
  assert.equal(seen![0], "https://api.github.com/repos/o/r/releases/latest");
  assert.equal(seen![1].credentials, "omit");
  assert.equal(seen![1].referrerPolicy, "no-referrer");
  assert.deepEqual(Object.keys(seen![1].headers as object), ["Accept"]);
  const kind = async (status: number, body: unknown, version = "0.1.10") =>
    (await checkUpdate(repo, version, reply(status, body))).kind;
  assert.equal(await kind(200, { tag_name: "v0.1.10" }), "current");
  assert.equal(await kind(404, {}), "none");
  assert.equal(await kind(403, {}), "failed");
  assert.equal(await kind(200, {}), "failed");
  assert.equal(await kind(200, { tag_name: "v1.0.0" }, ""), "failed");
});

test("a title is one short line without the model's wrapping", () => {
  assert.equal(cleanTitle('"Sorting a list."\nmore'), "Sorting a list");
  assert.equal(
    cleanTitle("<think>hm</think>\n\nTitle: 台北天氣。"),
    "台北天氣",
  );
  assert.equal(cleanTitle("<think>never ended"), "");
  assert.equal([...cleanTitle("x".repeat(100))].length, 60);
});
