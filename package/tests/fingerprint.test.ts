/** The fingerprint is calculated by pieces: it must be the one of the whole text, which 1.0.0 and 1.0.1 wrote at once. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { createHash } from "node:crypto";
import { fingerprintDataset } from "../../src/dataset/canonical";
import { formatRowId, type CanonicalDataset, type ColumnData } from "../../src/dataset/types";

/** As 1.0.1 calculated it. */
function atOnce(ds: Omit<CanonicalDataset, "fingerprint">): string {
  const payload = {
    id: ds.id,
    version: ds.version,
    parentFingerprint: ds.parentFingerprint,
    rowIds: ds.rowIds,
    rowProvenance: ds.rowProvenance ?? null,
    columns: ds.columns.map((c) => ({ meta: c.meta, valid: c.valid, values: c.values.map((v) => (typeof v === "bigint" ? v.toString() : v)) })),
  };
  return createHash("sha256").update(JSON.stringify(payload)).digest("hex");
}

const TEXTS = ["", "a", 'a "quote"', "back\\slash", "two\nlines\t\r", "é", "日本語", "👩‍🔬", "\u2028", "\u0000", "half \ud83d", ",", "[]"];

function data(rows: number, more: Partial<CanonicalDataset> = {}): Omit<CanonicalDataset, "fingerprint"> {
  const column = (name: string, storedType: ColumnData["meta"]["storedType"], value: (i: number) => unknown, meta: Partial<ColumnData["meta"]> = {}): ColumnData =>
    ({ meta: { id: `c_${name}`, name, storedType, identifierLike: false, ...meta }, valid: Array.from({ length: rows }, (_, i) => i % 7 !== 3), values: Array.from({ length: rows }, (_, i) => value(i)) as ColumnData["values"] });
  return {
    id: 'an "id"',
    version: 1,
    parentFingerprint: null,
    rowIds: Array.from({ length: rows }, (_, i) => formatRowId(i)),
    columns: [
      column("float", "Float", (i) => [i / 3, -0, 0, Infinity, -Infinity, 1e-310, 1e21][i % 7]),
      column("integer", "Integer", (i) => BigInt(i) * 9007199254740993n),
      column("boolean", "Boolean", (i) => i % 2 === 0),
      column("text", "Text", (i) => TEXTS[i % TEXTS.length], { inferenceLabel: undefined as never, numericAffix: { prefix: "€", suffix: "" } }),
      column("city", "Categorical", (i) => TEXTS[i % 3], { categories: TEXTS.slice(0, 3) }),
      column("day", "Date", () => "2024-12-31"),
      column("when", "Datetime", (i) => ({ epochMs: i * 1000 + 0.5, offsetMinutes: i % 2 ? 120 : null, naive: i % 2 === 0 })),
    ],
    ...more,
  };
}

describe("the fingerprint by pieces", () => {
  afterEach(() => vi.unstubAllGlobals());

  it.each([0, 1, 2, 1024, 1025, 8191, 8192, 8193, 16384, 20000])("%i rows, with every type of column: the one of the whole text", async (rows) => {
    const ds = data(rows);
    expect(await fingerprintDataset(ds)).toBe(atOnce(ds));
  });

  it("no column, a version, a parent, and the rows that made each row of a join", async () => {
    for (const more of [{ columns: [] }, { version: 12, parentFingerprint: "ab".repeat(32) }, { rowProvenance: Array.from({ length: 9000 }, (_, i) => `r${i}+r${i + 1}`) }] as Array<Partial<CanonicalDataset>>) {
      const ds = data(9000, more);
      expect(await fingerprintDataset(ds)).toBe(atOnce(ds));
    }
  });

  it("without the functions of Node.js, as in a browser: the same", async () => {
    vi.stubGlobal("process", undefined);
    const ds = data(9000);
    expect(await fingerprintDataset(ds)).toBe(atOnce(ds));
  });

  it("one value, one name or one missing cell changed: another fingerprint", async () => {
    const first = atOnce(data(10));
    const changes: Array<(ds: Omit<CanonicalDataset, "fingerprint">) => void> = [(ds) => (ds.columns[0]!.values[9] = 9.5), (ds) => (ds.columns[2]!.meta.name = "x"), (ds) => (ds.columns[3]!.valid[3] = true), (ds) => (ds.rowIds[0] = "r")];
    for (const change of changes) {
      const ds = data(10);
      change(ds);
      expect(await fingerprintDataset(ds)).not.toBe(first);
    }
  });
});
