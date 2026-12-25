/**
 * P-08 concatenate/align, P-09 duplicates, P-10 empty, P-11 sampling.
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { commitScan } from "../../src/preprocessing/import/commit";
import {
  concatenateDatasets,
  dropDuplicates,
  dropEmptyRows,
  dropEmptyColumns,
  sampleRows,
  FACTORY_SAMPLE,
  TableStructError,
  isEmptyRow,
} from "../../src/preprocessing/ops/table-struct";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { getOperation } from "../../src/pipeline/registry";
import { defaultsOf } from "../../src/core/params";
import "../../src/pipeline/ops";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

async function dsFrom(text: string, id = "ds") {
  const scan = scanDataset(text, { separator: ",", header: "present" });
  const result = await commitScan(scan, {
    datasetId: id,
    raggedPolicy: "reject",
    idColumnPolicy: "do_not_delete",
  });
  if (!result.ok) throw new Error(result.errors.join("; "));
  return result.dataset;
}

describe("P-08 concatenate / align", () => {
  it("stacks rows when names and types match", async () => {
    const a = await dsFrom("x,y\n1,2\n3,4\n", "a");
    const b = await dsFrom("x,y\n5,6\n", "b");
    const cat = await concatenateDatasets(a, b);
    expect(cat.rowIds).toHaveLength(3);
    expect(cat.columns.map((c) => c.meta.name)).toEqual(["x", "y"]);
    expect(cat.columns[0]!.values).toEqual([1n, 3n, 5n]);
  });

  it("refuses position-based concat when names differ", async () => {
    const a = await dsFrom("x\n1\n", "a");
    const b = await dsFrom("y\n2\n", "b");
    await expect(concatenateDatasets(a, b)).rejects.toThrow(TableStructError);
  });

  it("align-by-name pads missing columns", async () => {
    // Avoid boolean tokens 0/1 so x stays Integer.
    const a = await dsFrom("x,y\n10,20\n", "a");
    const b = await dsFrom("x,z\n30,90\n", "b");
    const cat = await concatenateDatasets(a, b, { alignByName: true });
    expect(cat.columns.map((c) => c.meta.name).sort()).toEqual(["x", "y", "z"]);
    expect(cat.rowIds).toHaveLength(2);
    const y = cat.columns.find((c) => c.meta.name === "y")!;
    expect(y.valid).toEqual([true, false]);
    const z = cat.columns.find((c) => c.meta.name === "z")!;
    expect(z.valid).toEqual([false, true]);
  });

  it("blocks incompatible types on shared names", async () => {
    const a = await dsFrom("x\n10\n", "a");
    const b = await dsFrom("x\nhello\n", "b");
    await expect(concatenateDatasets(a, b)).rejects.toThrow(/type mismatch/);
  });
});

describe("P-09 duplicates", () => {
  it("treats missing as equal and keeps earliest row", async () => {
    const ds = await dsFrom("a,b\n1,NA\n1,NA\n2,3\n", "d");
    const r = await dropDuplicates(ds);
    expect(r.removed).toBe(1);
    expect(r.dataset.rowIds).toEqual([ds.rowIds[0], ds.rowIds[2]]);
  });

  it("defaults to all columns", async () => {
    const ds = await dsFrom("a,b\n1,2\n1,3\n1,2\n", "d");
    const r = await dropDuplicates(ds);
    expect(r.removed).toBe(1);
    expect(r.dataset.rowIds).toHaveLength(2);
  });
});

describe("P-10 empty rows/columns", () => {
  it("drops fully-missing rows; zero is not empty", async () => {
    const ds = await dsFrom("a,b\n1,2\nNA,NA\n0,NA\n", "e");
    expect(isEmptyRow(ds, 1)).toBe(true);
    expect(isEmptyRow(ds, 2)).toBe(false);
    const r = await dropEmptyRows(ds);
    expect(r.removed).toBe(1);
    expect(r.dataset.rowIds).toHaveLength(2);
  });

  it("drops fully-missing columns", async () => {
    const ds = await dsFrom("a,b\n1,NA\n2,NA\n", "e");
    const r = await dropEmptyColumns(ds);
    expect(r.removed).toEqual(["b"]);
    expect(r.dataset.columns.map((c) => c.meta.name)).toEqual(["a"]);
  });
});

describe("P-11 sampling", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("exposes fixed factory defaults", () => {
    expect(FACTORY_SAMPLE.fraction).toBe(0.1);
    expect(FACTORY_SAMPLE.minRows).toBe(1);
    expect(FACTORY_SAMPLE.seed).toBe(0n);
    expect(FACTORY_SAMPLE.withReplacement).toBe(false);
  });

  it("samples by fraction with seed 0 deterministically", async () => {
    const lines = ["x"];
    for (let i = 0; i < 100; i++) lines.push(String(i));
    const ds = await dsFrom(lines.join("\n") + "\n", "s");
    const a = await sampleRows(ex, ds, { mode: "fraction", fraction: 0.1, seed: 0n });
    const b = await sampleRows(ex, ds, { mode: "fraction", fraction: 0.1, seed: 0n });
    expect(a.nSelected).toBe(10);
    expect(a.dataset.rowIds).toEqual(b.dataset.rowIds);
  });

  it("samples by absolute count", async () => {
    const lines = ["x"];
    for (let i = 0; i < 20; i++) lines.push(String(i));
    const ds = await dsFrom(lines.join("\n") + "\n", "s");
    const r = await sampleRows(ex, ds, { mode: "count", count: 5, seed: 0n });
    expect(r.nSelected).toBe(5);
  });

  it("stratified sampling preserves class proportions by largest remainder", async () => {
    const lines = ["cls,x"];
    for (let i = 0; i < 70; i++) lines.push(`A,${i}`);
    for (let i = 0; i < 30; i++) lines.push(`B,${i}`);
    const ds = await dsFrom(lines.join("\n") + "\n", "s");
    const r = await sampleRows(ex, ds, {
      mode: "count",
      count: 10,
      seed: 0n,
      stratifyColumn: "cls",
    });
    expect(r.nSelected).toBe(10);
    const cls = r.dataset.columns.find((c) => c.meta.name === "cls")!;
    const counts = { A: 0, B: 0 };
    for (let i = 0; i < cls.values.length; i++) {
      if (cls.valid[i]) {
        const v = String(cls.values[i]);
        if (v === "A" || v === "B") counts[v]++;
      }
    }
    // 70/30 of 10 → 7 and 3
    expect(counts.A).toBe(7);
    expect(counts.B).toBe(3);
  });

  it("refuses stratified sampling on numeric columns", async () => {
    const ds = await dsFrom("x\n1\n2\n3\n", "s");
    await expect(
      sampleRows(ex, ds, { stratifyColumn: "x", mode: "count", count: 1 }),
    ).rejects.toThrow(/Categorical or Boolean/);
  });
});

describe("factory defaults reach the Script builder", () => {
  it("sample_rows starts with the P-11 factory fraction and seed", () => {
    const d = defaultsOf(getOperation("sample_rows").params);
    expect(d.fraction).toBe(FACTORY_SAMPLE.fraction);
    expect(String(d.seed)).toBe("0");
    expect(d.mode).toBe("fraction");
  });
});
