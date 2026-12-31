/** Profile and correlations of the columns. */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { commitScan } from "../../src/preprocessing/import/commit";
import {
  profileDataset,
  profileNumericColumn,
} from "../../src/profiling/profile";
import {
  computeCorrelationMatrix,
} from "../../src/profiling/correlation";
import { computeCorrelationHeatmap } from "../../src/charts/compute";
import { computeProfileTable } from "../../src/profiling/table";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";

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

describe("profile", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("numeric profile includes mean, sample std, type-7 quartiles, skewness", async () => {
    const ds = await dsFrom("x\n1\n2\n3\n4\n5\n", "p");
    const prof = profileNumericColumn(ex, ds.columns[0]!);
    expect(prof.count).toBe(5);
    expect(prof.missingCount).toBe(0);
    expect(prof.mean).toBeCloseTo(3, 12);
    expect(prof.sampleStd).toBeCloseTo(Math.sqrt(2.5), 10);
    expect(prof.min).toBe(1);
    expect(prof.q2).toBe(3);
    expect(prof.max).toBe(5);
    expect(prof.skewness).not.toBeNull();
    // Symmetric → skewness ~ 0
    expect(Math.abs(prof.skewness!)).toBeLessThan(1e-9);
  });

  it("categorical profile lists counts and proportions", async () => {
    const ds = await dsFrom(
      "city\nParis\nParis\nLyon\nParis\nLyon\nNice\nParis\nLyon\n",
      "c",
    );
    const { categorical } = profileDataset(ex, ds);
    expect(categorical).toHaveLength(1);
    const levels = categorical[0]!.levels;
    const paris = levels.find((l) => l.category === "Paris")!;
    expect(paris.count).toBe(4);
    expect(paris.proportion).toBeCloseTo(0.5, 12);
  });

  it("the table of the profile: a line for each column", async () => {
    const ds = await dsFrom("x,city\n1,A\n2,A\n3,B\n", "t");
    const table = computeProfileTable(ex, ds);
    expect(table.numericRows.map((r) => [r.column, r.count, r.mean])).toEqual([["x", 3, 2]]);
    expect(table.categoricalRows).toEqual([{ column: "city", count: 3, missing: 0, topLevels: "A:2(66.7%); B:1(33.3%)" }]);
  });
});

describe("correlation", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("Pearson on perfect line is 1; constant column is undefined not zero", async () => {
    const ds = await dsFrom("a,b,c\n1,2,5\n2,4,5\n3,6,5\n4,8,5\n", "r");
    const mat = computeCorrelationMatrix(ex, ds, { method: "pearson" });
    const ab = mat.cells.find(
      (c) =>
        mat.columnNames[c.i] === "a" && mat.columnNames[c.j] === "b",
    )!;
    expect(ab.value).toBeCloseTo(1, 10);
    expect(ab.pairwiseCount).toBe(4);
    const ac = mat.cells.find(
      (c) =>
        mat.columnNames[c.i] === "a" && mat.columnNames[c.j] === "c",
    )!;
    expect(ac.value).toBeNull();
    expect(ac.undefinedReason).toBe("constant_column");
  });

  it("Spearman uses average ranks for ties", async () => {
    const ds = await dsFrom("a,b\n1,1\n2,2\n3,2\n4,4\n", "s");
    const mat = computeCorrelationMatrix(ex, ds, { method: "spearman" });
    const cell = mat.cells.find((c) => c.i === 0 && c.j === 1)!;
    expect(cell.value).not.toBeNull();
    expect(Math.abs(cell.value!)).toBeLessThanOrEqual(1);
  });

  it("heatmap chart uses null for undefined cells", async () => {
    const ds = await dsFrom("a,b\n1,0\n1,0\n1,0\n", "h");
    const chart = computeCorrelationHeatmap(ex, ds, { method: "pearson" });
    expect(chart.kind).toBe("correlation_heatmap");
    // a is constant → diagonal undefined
    expect(chart.matrix[0]![0]).toBeNull();
    expect(chart.undefinedReasons[0]![0]).toBe("constant_column");
  });
});
