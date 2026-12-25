/**
 * CSV edge cases (MVP plan 4.2, D19): each fixture in tests/fixtures/csv-edge goes through the
 * same import path as the Import page (scan → types → commit) and must import with the best guess
 * and a finding, or be refused with a clear message — never silently wrong.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import { defaultDraftSettings, runImport, type ImportOutcome } from "../../src/ui/pages/import/run-import";
import type { CanonicalDataset } from "../../src/dataset/types";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const dir = path.join(root, "tests/fixtures/csv-edge");

beforeAll(async () => {
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error("engine");
});

async function load(name: string): Promise<{ o: ImportOutcome; ds: CanonicalDataset; warnings: string; det: Record<string, { value: unknown; confidence: number; evidence: string }> }> {
  const o = await runImport(new Uint8Array(fs.readFileSync(path.join(dir, name))), defaultDraftSettings(), {}, "d");
  if (!o.base.ok) throw new Error(`${name}: ${o.base.errors.join(" ")}`);
  const f = o.final!;
  if (!f.ok) throw new Error(`${name}: ${f.errors.join(" ")}`);
  return { o, ds: f.dataset, warnings: f.warnings.join(" | "), det: o.base.detections as never };
}
async function refused(name: string): Promise<string> {
  const o = await runImport(new Uint8Array(fs.readFileSync(path.join(dir, name))), defaultDraftSettings(), {}, "d");
  if (o.base.ok && o.final?.ok) throw new Error(`${name} was imported`);
  return !o.base.ok ? o.base.errors.join(" ") : (o.final as { errors: string[] }).errors.join(" ");
}
const names = (ds: CanonicalDataset) => ds.columns.map((c) => c.meta.name);
const types = (ds: CanonicalDataset) => ds.columns.map((c) => c.meta.storedType);
const col = (ds: CanonicalDataset, n: string) => ds.columns.find((c) => c.meta.name === n)!;

describe("CSV edge cases", () => {
  it("1. trailing separator in the header: empty unnamed columns dropped; with values kept as col_<n>", async () => {
    let r = await load("01-trailing-sep.csv");
    expect(names(r.ds)).toEqual(["a", "b"]);
    expect(r.warnings).toMatch(/extra separator.*dropped/);
    r = await load("01b-trailing-values.csv");
    expect(names(r.ds)).toEqual(["a", "b", "col_3"]);
    expect(r.warnings).toMatch(/col_3/);
  });

  it("2. ragged rows: short rows padded and reported; long rows refused with their numbers", async () => {
    const r = await load("02-ragged-short.csv");
    expect(r.ds.rowIds.length).toBe(4);
    expect(r.warnings).toMatch(/row\(s\) 2, 4 have fewer fields/);
    expect(col(r.ds, "c").valid).toEqual([true, false, true, false]);
    expect(await refused("02b-ragged-long.csv")).toMatch(/row\(s\) 2, 4 have more fields than the header/);
  });

  it("3. encodings: BOMs, UTF-16 without BOM, Latin-1 / Windows-1252 with evidence", async () => {
    for (const f of ["03-utf8-bom.csv", "03b-utf16le-bom.csv", "03c-utf16be-bom.csv", "03d-utf16le-nobom.csv", "03e-latin1.csv"]) {
      const r = await load(f);
      expect(names(r.ds), f).toEqual(["name", "ville"]);
      expect(col(r.ds, "ville").values, f).toEqual(["Orléans", "Besançon"]);
    }
    expect((await load("03d-utf16le-nobom.csv")).det.encoding!.evidence).toMatch(/UTF-16 little-endian/);
    const w = await load("03e-latin1.csv");
    expect(w.det.encoding!.value).toBe("windows-1252");
    expect(w.det.encoding!.evidence).toMatch(/Not valid UTF-8/);
    expect(col((await load("03f-cp1252.csv")).ds, "name").values).toEqual(["Café", "Thé"]);
  });

  it("4. line endings CRLF, CR and mixed", async () => {
    for (const f of ["04-crlf.csv", "04b-cr.csv", "04c-mixed.csv"]) {
      const r = await load(f);
      expect(types(r.ds), f).toEqual(["Integer", "Integer"]);
      expect(col(r.ds, "a").values[0], f).toBe(1n);
    }
    expect((await load("04c-mixed.csv")).ds.rowIds.length).toBe(3);
  });

  it("5. quotes: separators, doubled quotes and newlines inside; an unbalanced quote is reported", async () => {
    const r = await load("05-quoted.csv");
    expect(col(r.ds, "text").values).toEqual(["hello, world", 'say "hi"', "two\nlines"]);
    expect((await load("05b-unbalanced.csv")).warnings).toMatch(/quote opened near data row 2 is never closed/);
  });

  it("6. Excel's sep= first line gives the separator and is not data", async () => {
    const r = await load("06-sep-line.csv");
    expect(names(r.ds)).toEqual(["a", "b"]);
    expect(r.ds.rowIds.length).toBe(2);
    expect(r.warnings).toMatch(/sep=;/);
  });

  it("7. blank lines around and inside are skipped and counted", async () => {
    const r = await load("07-blank-lines.csv");
    expect(r.ds.rowIds.length).toBe(3);
    expect(r.warnings).toMatch(/3 blank line/);
  });

  it("8. # comment lines detected when consistent", async () => {
    const r = await load("08-comments.csv");
    expect(names(r.ds)).toEqual(["a", "b"]);
    expect(r.ds.rowIds.length).toBe(2);
    expect(r.warnings).toMatch(/3 line\(s\) starting with "#" were read as comments/);
  });

  it("9. duplicate and empty header names made unique and reported", async () => {
    const r = await load("09-dup-headers.csv");
    expect(names(r.ds)).toEqual(["a", "a_2", "col_3", "b", "col_5"]);
    expect(r.warnings).toMatch(/a→a_2/);
    expect(r.warnings).toMatch(/col_3, col_5/);
  });

  it("10. whitespace around values and separators", async () => {
    const r = await load("10-whitespace.csv");
    expect(names(r.ds)).toEqual(["a", "b", "c"]);
    expect(types(r.ds)).toEqual(["Integer", "Float", "Text"]);
    expect(col(r.ds, "c").values).toEqual(["x", "y"]);
  });

  it("11. decimal comma, thousands separator (best guess, marked ambiguous), both in one file", async () => {
    expect(col((await load("11-decimal-comma.csv")).ds, "a").values).toEqual([1.5, 3.25, 10.75]);
    const th = await load("11b-thousands.csv");
    expect(col(th.ds, "a").values).toEqual([1234n, 12500n, 999n]);
    expect(th.det.thousands!.confidence).toBeLessThan(1);
    expect(th.det.thousands!.evidence).toMatch(/Ambiguous/);
    expect(col((await load("11c-both.csv")).ds, "a").values).toEqual([1234.5, 12500.25, 7.5]);
  });

  it("12. currency and percent signs: read as numbers with the sign recorded (best guess, D4)", async () => {
    const r = await load("12-currency.csv");
    expect(col(r.ds, "price").values).toEqual([12.5, 3, 100.25]);
    expect(col(r.ds, "item").meta.storedType).toBe("Text");
  });

  it("13. scientific notation and inf / nan spellings", async () => {
    const r = await load("13-sci-inf.csv");
    expect(col(r.ds, "x").values).toEqual([0.001, 25000, -300, 4, 5]);
    expect(col(r.ds, "y").meta.storedType).toBe("Float");
  });

  it("14. leading-zero codes stay text", async () => {
    expect(col((await load("14-leading-zeros.csv")).ds, "code").meta.storedType).toBe("Text");
  });

  it("15. booleans: yes/no, true/false, and 1/0 only when the column is exactly {0, 1}", async () => {
    expect(types((await load("15-booleans.csv")).ds)).toEqual(["Boolean", "Boolean", "Boolean", "Integer"]);
  });

  it("16. NA tokens: NA, N/A, null, -, ?, empty", async () => {
    const a = col((await load("16-na.csv")).ds, "a");
    expect(a.meta.storedType).toBe("Integer");
    expect(a.valid).toEqual([true, false, false, false, false, false, false, true]);
  });

  it("17. several date formats in a column: reported with the most frequent format proposed", async () => {
    const r = await load("17-dates.csv");
    expect(r.warnings).toMatch(/2 formats \(YYYY-MM-DD ×3, DD\/MM\/YYYY ×1\).*set its date format to YYYY-MM-DD/);
  });

  it("18. a single-column file", async () => {
    const r = await load("18-single-column.csv");
    expect(names(r.ds)).toEqual(["value"]);
    expect(r.ds.rowIds.length).toBe(3);
  });

  it("19. very wide and very long lines", async () => {
    expect((await load("19-wide.csv")).ds.columns.length).toBe(2000);
    expect((col((await load("19b-long-field.csv")).ds, "text").values[0] as string).length).toBe(200000);
  });

  it("20. empty file and header-only file: a clear message", async () => {
    expect(await refused("20-empty.csv")).toMatch(/The file is empty/);
    expect(await refused("20b-header-only.csv")).toMatch(/header \(a, b, c\) but no data rows/);
  });
});
