/**
 * Minimal ZIP (store method).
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

export interface ZipEntry {
  path: string;
  data: Uint8Array;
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

export function isZipBytes(buf: Uint8Array): boolean {
  return buf.length >= 4 && readU32(buf, 0) === 0x04034b50;
}

async function inflateRaw(data: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === "undefined") throw new Error("Compressed ZIP files cannot be read here. Use Node.js 22.12 or later, or a ZIP saved without compression.");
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
    if (name.includes("..") || name.startsWith("/") || name.includes("\\")) throw new Error(`ZIP entry "${name}" refused (path traversal)`);
    if (/\.(exe|dll|so|dylib|bat|cmd|sh)$/i.test(name)) throw new Error(`ZIP entry "${name}" refused (executable content)`);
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
