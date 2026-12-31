/** The SKILL.md files of a .zip or .skill, read in the browser. Only those entries are ever unpacked. */

export const ARCHIVE_LIMITS = {
  bytes: 20 * 1024 * 1024,
  entries: 4000,
  /** One SKILL.md, unpacked. */
  file: 1024 * 1024,
  /** All of them together, unpacked. */
  total: 4 * 1024 * 1024,
};

export type ArchiveProblem = "broken" | "encrypted" | "tooBig" | "method";

export class ArchiveError extends Error {
  problem: ArchiveProblem;
  constructor(problem: ArchiveProblem) {
    super(problem);
    this.problem = problem;
  }
}

const END = 0x06054b50,
  CENTRAL = 0x02014b50,
  LOCAL = 0x04034b50;

function crc32(data: Uint8Array): number {
  let crc = ~0;
  for (const byte of data) {
    crc ^= byte;
    for (let i = 0; i < 8; i++) crc = (crc >>> 1) ^ (0xedb88320 & -(crc & 1));
  }
  return ~crc >>> 0;
}

/** Unpack one deflated entry, stopping as soon as it is larger than it may be, whatever it claimed. */
async function inflate(data: Uint8Array, most: number): Promise<Uint8Array> {
  const out = new Blob([data as BlobPart])
    .stream()
    .pipeThrough(new DecompressionStream("deflate-raw"))
    .getReader();
  const parts: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    let step: ReadableStreamReadResult<Uint8Array>;
    try {
      step = await out.read();
    } catch {
      throw new ArchiveError("broken");
    }
    if (step.done) break;
    size += step.value.length;
    if (size > most) {
      void out.cancel().catch(() => {});
      throw new ArchiveError("tooBig");
    }
    parts.push(step.value);
  }
  return new Uint8Array(await new Blob(parts as BlobPart[]).arrayBuffer());
}

export async function skillTexts(buffer: ArrayBuffer): Promise<string[]> {
  if (buffer.byteLength > ARCHIVE_LIMITS.bytes)
    throw new ArchiveError("tooBig");
  const bytes = new Uint8Array(buffer),
    view = new DataView(buffer);
  // the end record is last, after at most 64 KiB of comment
  let end = -1;
  for (
    let i = bytes.length - 22;
    i >= Math.max(0, bytes.length - 22 - 0xffff);
    i--
  )
    if (view.getUint32(i, true) === END) {
      end = i;
      break;
    }
  if (end < 0) throw new ArchiveError("broken");
  const count = view.getUint16(end + 10, true);
  let at = view.getUint32(end + 16, true);
  // ZIP64 marks: far larger than anything a skill needs
  if (count === 0xffff || at === 0xffffffff || count > ARCHIVE_LIMITS.entries)
    throw new ArchiveError("tooBig");
  const found: string[] = [];
  let total = 0;
  for (let n = 0; n < count; n++) {
    if (at + 46 > end || view.getUint32(at, true) !== CENTRAL)
      throw new ArchiveError("broken");
    const flags = view.getUint16(at + 8, true),
      method = view.getUint16(at + 10, true),
      crc = view.getUint32(at + 16, true),
      packed = view.getUint32(at + 20, true),
      nameLength = view.getUint16(at + 28, true),
      skip = view.getUint16(at + 30, true) + view.getUint16(at + 32, true),
      local = view.getUint32(at + 42, true);
    const name = new TextDecoder().decode(
      bytes.subarray(at + 46, at + 46 + nameLength),
    );
    at += 46 + nameLength + skip;
    const parts = name.split("/");
    if (parts.at(-1) !== "SKILL.md" || parts[0] === "__MACOSX") continue;
    if (flags & 1) throw new ArchiveError("encrypted");
    if (method !== 0 && method !== 8) throw new ArchiveError("method");
    if (local + 30 > bytes.length || view.getUint32(local, true) !== LOCAL)
      throw new ArchiveError("broken");
    const start =
      local +
      30 +
      view.getUint16(local + 26, true) +
      view.getUint16(local + 28, true);
    if (start + packed > bytes.length) throw new ArchiveError("broken");
    const data = bytes.subarray(start, start + packed);
    const most = Math.min(ARCHIVE_LIMITS.file, ARCHIVE_LIMITS.total - total);
    if (method === 0 && data.length > most) throw new ArchiveError("tooBig");
    const file = method === 0 ? data : await inflate(data, most);
    if (crc32(file) !== crc) throw new ArchiveError("broken");
    total += file.length;
    found.push(new TextDecoder().decode(file));
  }
  return found;
}
