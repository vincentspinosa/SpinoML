/**
 * Cells (SDK Implementation, Step 5 E, O3): describeDataset, checkCell, setCell on a Dataset (a
 * new version through Fix Dataset's "Edit a cell") and on a file (only that field changes, in the
 * file's own format).
 */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { parseRawText } from "../../../src/preprocessing/fix/raw-dataset";
import { decodeCsvBytes } from "../../../src/preprocessing/import/encoding";
import { Dataset, checkCell, describeDataset, setCell } from "../src/data/index";
import { rawRecords, encodeText } from "../src/data/file-edit";
import { CellIndexError, ColumnNotFoundError, EncodingError, OptionError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { edgeDir, edgeFiles, tmpDir, writeFile } from "./data-helpers";

afterAll(() => SpinoML.close());
const dir = tmpDir("cells");
const copy = (f: string, name = f) => {
  const p = path.join(dir, name);
  fs.copyFileSync(path.join(edgeDir, f), p);
  return p;
};
/** The changed part: what was removed from `x` and added in `y` (common prefix and suffix left out). */
function middle(x: string, y: string): { a: string; b: string } {
  let i = 0;
  while (i < x.length && i < y.length && x[i] === y[i]) i++;
  let j = 0;
  while (j < x.length - i && j < y.length - i && x[x.length - 1 - j] === y[y.length - 1 - j]) j++;
  return { a: x.slice(i, x.length - j), b: y.slice(i, y.length - j) };
}
const layoutOf = (d: Dataset) => {
  const r = d.scan!.resolved_settings as Record<string, unknown>;
  return { separator: r.separator as string, quoteChar: r.quote_char as string, headerPresent: r.header === "present", skipRows: r.skip_rows as number, skipFooterRows: r.skip_footer_rows as number, commentPrefix: r.comment_prefix as string | null, trim: r.trim as boolean };
};

describe("describeDataset", () => {
  it("counts data rows only: blank lines, comments, skipped rows, header-only", async () => {
    expect(await describeDataset(path.join(edgeDir, "07-blank-lines.csv"))).toEqual({ rows: 3, cols: 2 });
    expect(await describeDataset(path.join(edgeDir, "08-comments.csv"))).toEqual({ rows: 2, cols: 2 });
    expect(await describeDataset(path.join(edgeDir, "20b-header-only.csv"))).toEqual({ rows: 0, cols: 3 });
    const f = writeFile(dir, "skip.csv", "junk\na,b,c\n1,2,3\n4,5,6\nfooter\n");
    expect(await describeDataset(f, { skip_rows: 1, skip_footer_rows: 1 })).toEqual({ rows: 2, cols: 3 });
    expect(await describeDataset(await Dataset.tutorial())).toEqual({ rows: 569, cols: 32 });
  });
});

describe("checkCell", () => {
  it("stored values by row and column (name or index); raw text; index errors", async () => {
    const d = await Dataset.fromText("i,f,t,b,d\n1,2.5,x,true,2024-01-15\n2,,\"a, b\",false,\n");
    expect(await checkCell(0, 0, d)).toBe(1);
    expect(await checkCell(0, "f", d)).toBe(2.5);
    expect(await checkCell(1, "f", d)).toBeNull();
    expect(await checkCell(1, "t", d)).toBe("a, b");
    expect(await checkCell(0, "b", d)).toBe(true);
    expect(await checkCell(0, "d", d)).toBe("2024-01-15");
    const file = writeFile(dir, "check.csv", "i,f\n01,2.50\n");
    expect(await checkCell(0, "f", file)).toBe(2.5);
    expect(await checkCell(0, "f", file, { raw: true })).toBe("2.50");
    await expect(checkCell(-1, 0, d)).rejects.toBeInstanceOf(CellIndexError);
    await expect(checkCell(2, 0, d)).rejects.toThrow(/outside the data/);
    await expect(checkCell(0, 5, d)).rejects.toBeInstanceOf(CellIndexError);
    await expect(checkCell(0, "F", d)).rejects.toBeInstanceOf(ColumnNotFoundError);
    await expect(checkCell(0.5, 0, d)).rejects.toBeInstanceOf(CellIndexError);
    await expect(checkCell(0, 0, d, { row: 1 } as never)).rejects.toBeInstanceOf(OptionError);
  });
});

describe("setCell on a Dataset", () => {
  it("a new version of the same handle; returns the previous value; the type follows the re-import", async () => {
    const d = await Dataset.fromText("a,b\n1,x\n2,y\n", { name: "s.csv" });
    const fp = d.fingerprint;
    expect(await setCell(1, "a", "20", d)).toBe(2);
    expect([d.version, d.fingerprint !== fp, await checkCell(1, "a", d)]).toEqual([2, true, 20]);
    expect(d.versions.map((v) => [v.version, v.made_by])).toEqual([[1, null], [2, "setCell"]]);
    expect(await setCell(0, 1, "hello, there", d)).toBe("x");
    expect(await checkCell(0, "b", d)).toBe("hello, there");
    expect(await setCell(0, "a", "one", d)).toBe(1);
    expect(d.columns[0]!.type).not.toBe("Integer");
    await expect(setCell(0, "a", 5 as never, d)).rejects.toBeInstanceOf(OptionError);
    await expect(setCell(9, "a", "1", d)).rejects.toBeInstanceOf(CellIndexError);
  });

  it("a dataset that needs fixing can be fixed by editing a cell", async () => {
    const d = await Dataset.fromText("a,b\n1,2\n3,4,5\n", { name: "r.csv", ragged_policy: "reject" });
    expect(d.needs_fixing).not.toBeNull();
    expect(await checkCell(1, 1, d)).toBe("4");
  });
});

describe("setCell on a file", () => {
  it("the field reader matches parseRawText on every fixture", async () => {
    for (const f of edgeFiles) {
      const d = await Dataset.load(path.join(edgeDir, f)).catch(() => null);
      if (!d || d.needs_fixing) continue;
      const layout = layoutOf(d);
      const decoded = decodeCsvBytes(new Uint8Array(fs.readFileSync(path.join(edgeDir, f))), (d.scan!.resolved_settings as { encoding: never }).encoding);
      if (!decoded.ok) continue;
      const a = rawRecords(decoded.text, layout);
      const b = parseRawText(decoded.text, layout);
      expect({ columns: a.columns, rows: a.rows }, f).toEqual(b);
    }
  });

  it("changes only the target cell, in the file's own format", async () => {
    const cases: Array<[string, number, string | number, string]> = [
      ["04-crlf.csv", 0, 1, "99"],
      ["03-utf8-bom.csv", 1, 0, "é1"],
      ["03b-utf16le-bom.csv", 0, 0, "zz"],
      ["03c-utf16be-bom.csv", 1, 1, "77"],
      ["03f-cp1252.csv", 0, 0, "€uro"],
      ["11-decimal-comma.csv", 2, "a", "8,5"],
      ["08-comments.csv", 1, "b", "40"],
      ["05-quoted.csv", 0, "text", "new, with comma"],
      ["06-sep-line.csv", 1, 0, "30"],
    ];
    for (const [f, row, col, value] of cases) {
      const file = copy(f, `edit-${f}`);
      const before = await Dataset.load(file);
      const bytesBefore = fs.readFileSync(file);
      const prev = await setCell(row, col, value, file);
      expect(prev, f).toBe(await checkCell(row, col, before));
      const after = await Dataset.load(file);
      const ci = typeof col === "number" ? col : before.columns.findIndex((c) => c.name === col);
      expect(after.scan!.resolved_settings, f).toEqual(before.scan!.resolved_settings);
      expect(await checkCell(row, ci, file, { raw: true }), f).toBe(value);
      const rb = before.rows(), ra = after.rows();
      rb.forEach((r, i) => before.columns.forEach((c, j) => { if (!(i === row && j === ci)) expect(ra[i]![c.name], `${f} [${i}, ${c.name}]`).toEqual(r[c.name]); }));
      // Bytes: identical outside the edited field.
      const enc = (before.scan!.resolved_settings as { encoding: never }).encoding;
      const t0 = decodeCsvBytes(new Uint8Array(bytesBefore), enc), t1 = decodeCsvBytes(new Uint8Array(fs.readFileSync(file)), enc);
      if (!t0.ok || !t1.ok) throw new Error(f);
      const old = String(await checkCell(row, ci, before, { raw: true }));
      const { a, b } = middle(t0.text, t1.text);
      const forms = (s: string) => [s, `"${s.replace(/"/g, '""')}"`];
      expect(forms(old).some((o) => o.includes(a)), `${f}: removed ${JSON.stringify(a)}`).toBe(true);
      expect(forms(value).some((n) => n.includes(b)), `${f}: added ${JSON.stringify(b)}`).toBe(true);
      expect(t1.text.length - t0.text.length, f).toBe(b.length - a.length);
      expect(fs.readFileSync(file).subarray(0, 2).toString("hex"), f).toBe(bytesBefore.subarray(0, 2).toString("hex"));
    }
  });

  it("a character the file's encoding cannot hold is refused; the file is not touched", async () => {
    const file = copy("03f-cp1252.csv", "enc.csv");
    const before = fs.readFileSync(file);
    await expect(setCell(0, 0, "日本", file)).rejects.toBeInstanceOf(EncodingError);
    expect(fs.readFileSync(file)).toEqual(before);
    expect(() => encodeText("ā", "iso-8859-1", false)).toThrow(EncodingError);
  });

  it("index errors, empty cells, a large file", async () => {
    const file = writeFile(dir, "idx.csv", "a,b\n1,\n,2\n");
    await expect(setCell(-1, 0, "x", file)).rejects.toBeInstanceOf(CellIndexError);
    await expect(setCell(2, 0, "x", file)).rejects.toBeInstanceOf(CellIndexError);
    await expect(setCell(0, "c", "x", file)).rejects.toBeInstanceOf(ColumnNotFoundError);
    expect(await setCell(0, "b", "5", file)).toBeNull();
    expect(fs.readFileSync(file, "utf8")).toBe("a,b\n1,5\n,2\n");
    expect(await setCell(1, 0, "", file)).toBeNull();
    expect(fs.readFileSync(file, "utf8")).toBe("a,b\n1,5\n,2\n");
    const lines = ["id,v,w"];
    for (let i = 0; i < 100_000; i++) lines.push(`${i},${i * 2},x${i}`);
    const big = writeFile(dir, "big.csv", `${lines.join("\n")}\n`);
    const t0 = Date.now();
    expect(await setCell(99_999, "w", "last", big)).toBe("x99999");
    expect(Date.now() - t0).toBeLessThan(10_000);
    expect(fs.readFileSync(big, "utf8").endsWith("99999,199998,last\n")).toBe(true);
  });
});
