/** ZIP files written by other programs: compressed entries, UTF-8 names, damaged data. */
import { describe, expect, it } from "vitest";
import { deflateRawSync } from "node:zlib";
import { crc32, unzip, type ZipEntry } from "../../src/project/zip";

const enc = new TextEncoder();

/** A deflated ZIP, as an operating system writes it (method 8, data after local headers). */
function zipDeflated(entries: ZipEntry[]): Uint8Array {
  const parts: Uint8Array[] = [];
  const central: Uint8Array[] = [];
  let off = 0;
  const u16 = (n: number) => new Uint8Array([n & 255, (n >>> 8) & 255]);
  const u32 = (n: number) => new Uint8Array([n & 255, (n >>> 8) & 255, (n >>> 16) & 255, (n >>> 24) & 255]);
  const cat = (xs: Uint8Array[]) => {
    const out = new Uint8Array(xs.reduce((s, x) => s + x.length, 0));
    let o = 0;
    for (const x of xs) {
      out.set(x, o);
      o += x.length;
    }
    return out;
  };
  for (const e of entries) {
    const name = enc.encode(e.path);
    const comp = new Uint8Array(deflateRawSync(e.data));
    const head = cat([u32(0x04034b50), u16(20), u16(0x0800), u16(8), u16(0), u16(0), u32(crc32(e.data)), u32(comp.length), u32(e.data.length), u16(name.length), u16(0), name]);
    central.push(cat([u32(0x02014b50), u16(20), u16(20), u16(0x0800), u16(8), u16(0), u16(0), u32(crc32(e.data)), u32(comp.length), u32(e.data.length), u16(name.length), u16(0), u16(0), u16(0), u16(0), u32(0), u32(off), name]));
    parts.push(head, comp);
    off += head.length + comp.length;
  }
  const cd = cat(central);
  return cat([...parts, cd, u32(0x06054b50), u16(0), u16(0), u16(entries.length), u16(entries.length), u32(cd.length), u32(off), u16(0)]);
}

describe("ZIP files", () => {
  it("deflated entries and UTF-8 names are read; damaged data is refused", async () => {
    const z = zipDeflated([{ path: "données/é.txt", data: enc.encode("x".repeat(1000)) }]);
    const back = await unzip(z);
    expect(back[0]!.path).toBe("données/é.txt");
    expect(new TextDecoder().decode(back[0]!.data)).toBe("x".repeat(1000));
    const bad = z.slice();
    const at = 30 + enc.encode("données/é.txt").length + 1; // inside the compressed data
    bad[at] = (bad[at]! ^ 0x5a) & 255;
    await expect(unzip(bad)).rejects.toThrow();
  });
});
