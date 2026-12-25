/**
 * Minimal ZIP (store method) for F-24 project containers.
 * No third-party ZIP dependency — CRC-32 + local/central headers only.
 */

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    t[n] = c >>> 0;
  }
  return t;
})();

export function crc32(data: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < data.length; i++) {
    c = CRC_TABLE[(c ^ data[i]!) & 0xff]! ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function u16(n: number): Uint8Array {
  const b = new Uint8Array(2);
  b[0] = n & 0xff;
  b[1] = (n >>> 8) & 0xff;
  return b;
}

function u32(n: number): Uint8Array {
  const b = new Uint8Array(4);
  b[0] = n & 0xff;
  b[1] = (n >>> 8) & 0xff;
  b[2] = (n >>> 16) & 0xff;
  b[3] = (n >>> 24) & 0xff;
  return b;
}

function concat(parts: Uint8Array[]): Uint8Array {
  let n = 0;
  for (const p of parts) n += p.length;
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

export interface ZipEntry {
  path: string;
  data: Uint8Array;
}

/** Build an uncompressed (store) ZIP archive. */
export function zipStore(entries: ZipEntry[]): Uint8Array {
  const locals: Uint8Array[] = [];
  const centrals: Uint8Array[] = [];
  let offset = 0;
  const enc = new TextEncoder();

  for (const e of entries) {
    if (e.path.includes("\\") || e.path.startsWith("/")) {
      throw new Error(`Illegal ZIP path: ${e.path}`);
    }
    const name = enc.encode(e.path);
    const crc = crc32(e.data);
    const size = e.data.length;
    const local = concat([
      u32(0x04034b50),
      u16(20), // version needed
      u16(0x0800), // flags: names are UTF-8
      u16(0), // method store
      u16(0),
      u16(0), // time/date
      u32(crc),
      u32(size),
      u32(size),
      u16(name.length),
      u16(0), // extra
      name,
      e.data,
    ]);
    const central = concat([
      u32(0x02014b50),
      u16(20),
      u16(20),
      u16(0x0800),
      u16(0),
      u16(0),
      u16(0),
      u32(crc),
      u32(size),
      u32(size),
      u16(name.length),
      u16(0),
      u16(0),
      u16(0),
      u16(0),
      u32(0),
      u32(offset),
      name,
    ]);
    locals.push(local);
    centrals.push(central);
    offset += local.length;
  }

  const centralDir = concat(centrals);
  const end = concat([
    u32(0x06054b50),
    u16(0),
    u16(0),
    u16(entries.length),
    u16(entries.length),
    u32(centralDir.length),
    u32(offset),
    u16(0),
  ]);
  return concat([...locals, centralDir, end]);
}

function readU16(buf: Uint8Array, o: number): number {
  return buf[o]! | (buf[o + 1]! << 8);
}

function readU32(buf: Uint8Array, o: number): number {
  return (
    (buf[o]! |
      (buf[o + 1]! << 8) |
      (buf[o + 2]! << 16) |
      (buf[o + 3]! << 24)) >>>
    0
  );
}

/** Read store-method ZIP entries. Refuses compressed / encrypted members. */
export function unzipStore(buf: Uint8Array): ZipEntry[] {
  if (buf.length < 22 || readU32(buf, 0) !== 0x04034b50) {
    throw new Error("Not a ZIP archive (missing local file header)");
  }
  // Find EOCD
  let eocd = -1;
  for (let i = buf.length - 22; i >= 0; i--) {
    if (readU32(buf, i) === 0x06054b50) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) throw new Error("ZIP end of central directory not found");
  const nEntries = readU16(buf, eocd + 10);
  let cdOff = readU32(buf, eocd + 16);
  const entries: ZipEntry[] = [];
  const dec = new TextDecoder();

  for (let i = 0; i < nEntries; i++) {
    if (readU32(buf, cdOff) !== 0x02014b50) {
      throw new Error("Corrupt ZIP central directory");
    }
    const method = readU16(buf, cdOff + 10);
    const crc = readU32(buf, cdOff + 16);
    const compSize = readU32(buf, cdOff + 20);
    const uncompSize = readU32(buf, cdOff + 24);
    const nameLen = readU16(buf, cdOff + 28);
    const extraLen = readU16(buf, cdOff + 30);
    const commentLen = readU16(buf, cdOff + 32);
    const localOff = readU32(buf, cdOff + 42);
    const name = dec.decode(buf.subarray(cdOff + 46, cdOff + 46 + nameLen));

    if (method !== 0) {
      throw new Error(
        `ZIP entry "${name}" uses compression method ${method} — only store (0) is supported`,
      );
    }
    if (readU32(buf, localOff) !== 0x04034b50) {
      throw new Error(`ZIP entry "${name}" local header missing`);
    }
    const locNameLen = readU16(buf, localOff + 26);
    const locExtra = readU16(buf, localOff + 28);
    const dataStart = localOff + 30 + locNameLen + locExtra;
    const data = buf.subarray(dataStart, dataStart + uncompSize);
    if (data.length !== uncompSize || compSize !== uncompSize) {
      throw new Error(`ZIP entry "${name}" size mismatch`);
    }
    if (crc32(data) !== crc) {
      throw new Error(`ZIP entry "${name}" CRC-32 mismatch — refusing tamper`);
    }
    // Refuse path traversal / absolute / executable-looking names
    if (name.includes("..") || name.startsWith("/") || name.includes("\\")) {
      throw new Error(`ZIP entry "${name}" refused (path traversal) (F-24)`);
    }
    if (/\.(exe|dll|so|dylib|bat|cmd|sh)$/i.test(name)) {
      throw new Error(
        `ZIP entry "${name}" refused (executable content) (F-24)`,
      );
    }
    entries.push({ path: name, data: new Uint8Array(data) });
    cdOff += 46 + nameLen + extraLen + commentLen;
  }
  return entries;
}

export function isZipBytes(buf: Uint8Array): boolean {
  return buf.length >= 4 && readU32(buf, 0) === 0x04034b50;
}

async function inflateRaw(data: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === "undefined") throw new Error("This browser cannot read compressed ZIP files. Use a recent browser, or a ZIP saved without compression.");
  const input = new ReadableStream<BufferSource>({
    start(c) {
      c.enqueue(new Uint8Array(data));
      c.close();
    },
  });
  const reader = input.pipeThrough(new DecompressionStream("deflate-raw")).getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.length;
  }
  const out = new Uint8Array(total);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  return out;
}

/**
 * Read any ordinary ZIP: stored (SpinoML's own) or deflated (made by an operating system or another
 * tool), names in UTF-8. Folders, macOS resource forks (`__MACOSX/`) and `.DS_Store` are skipped.
 * Entries keep the archive's order. Same refusals as `unzipStore` (path traversal, executables, CRC).
 */
export async function unzip(buf: Uint8Array): Promise<ZipEntry[]> {
  if (buf.length < 22 || readU32(buf, 0) !== 0x04034b50) throw new Error("Not a ZIP archive (missing local file header)");
  let eocd = -1;
  for (let i = buf.length - 22; i >= Math.max(0, buf.length - 22 - 0xffff); i--) {
    if (readU32(buf, i) === 0x06054b50) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) throw new Error("ZIP end of central directory not found");
  const nEntries = readU16(buf, eocd + 10);
  let cdOff = readU32(buf, eocd + 16);
  const entries: ZipEntry[] = [];
  const utf8 = new TextDecoder();
  const strictUtf8 = new TextDecoder("utf-8", { fatal: true });
  const latin1 = new TextDecoder("latin1");
  // Without the UTF-8 flag, most tools still write UTF-8; older ones a legacy code page.
  const decodeName = (raw: Uint8Array, flagged: boolean): string => {
    if (flagged) return utf8.decode(raw);
    try {
      return strictUtf8.decode(raw);
    } catch {
      return latin1.decode(raw);
    }
  };
  for (let i = 0; i < nEntries; i++) {
    if (readU32(buf, cdOff) !== 0x02014b50) throw new Error("Corrupt ZIP central directory");
    const flags = readU16(buf, cdOff + 8);
    const method = readU16(buf, cdOff + 10);
    const crc = readU32(buf, cdOff + 16);
    const compSize = readU32(buf, cdOff + 20);
    const uncompSize = readU32(buf, cdOff + 24);
    const nameLen = readU16(buf, cdOff + 28);
    const extraLen = readU16(buf, cdOff + 30);
    const commentLen = readU16(buf, cdOff + 32);
    const localOff = readU32(buf, cdOff + 42);
    const rawName = buf.subarray(cdOff + 46, cdOff + 46 + nameLen);
    const name = decodeName(rawName, (flags & 0x0800) !== 0);
    cdOff += 46 + nameLen + extraLen + commentLen;
    const base = name.split("/").pop() ?? "";
    if (name.endsWith("/") || name.startsWith("__MACOSX/") || base === ".DS_Store") continue;
    if (flags & 0x0001) throw new Error(`ZIP entry "${name}" is encrypted: SpinoML cannot read it.`);
    if (name.includes("..") || name.startsWith("/") || name.includes("\\")) throw new Error(`ZIP entry "${name}" refused (path traversal) (F-24)`);
    if (/\.(exe|dll|so|dylib|bat|cmd|sh)$/i.test(name)) throw new Error(`ZIP entry "${name}" refused (executable content) (F-24)`);
    if (readU32(buf, localOff) !== 0x04034b50) throw new Error(`ZIP entry "${name}" local header missing`);
    const dataStart = localOff + 30 + readU16(buf, localOff + 26) + readU16(buf, localOff + 28);
    const raw = buf.subarray(dataStart, dataStart + compSize);
    let data: Uint8Array;
    if (method === 0) data = new Uint8Array(raw);
    else if (method === 8) data = await inflateRaw(raw);
    else throw new Error(`ZIP entry "${name}" uses compression method ${method}: only stored and deflated entries can be read.`);
    if (data.length !== uncompSize) throw new Error(`ZIP entry "${name}" size mismatch`);
    if (crc32(data) !== crc) throw new Error(`ZIP entry "${name}" CRC-32 mismatch: the file is damaged.`);
    entries.push({ path: name, data });
  }
  return entries;
}
