/**
 * P-35 preprocessing diagnostics + F-36 profiling / correlation.
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { commitScan } from "../../src/preprocessing/import/commit";
import {
  buildPrepDiagnostic,
  formatPrepDiagnostic,
  P35_WARNING,
  snapshotStage,
} from "../../src/preprocessing/diagnostics";
import {
  adjustedFisherPearsonSkewness,
  profileDataset,
  profileNumericColumn,
} from "../../src/profiling/profile";
import {
  averageRanks,
  computeCorrelationMatrix,
} from "../../src/profiling/correlation";
import {
  computeCorrelationHeatmap,
  computeProfileTable,
} from "../../src/charts/compute";
import { chartValuesToCsv } from "../../src/charts/export-values";
import { dropDuplicates } from "../../src/preprocessing/ops/table-struct";
import { applyStandardScale } from "../../src/preprocessing/ops/numeric-column";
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

describe("P-35 preprocessing diagnostics", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("snapshots counts and carries the appropriateness warning", async () => {
    const before = await dsFrom("a,b\n1,2\n1,2\n3,4\n", "d");
    const after = await dropDuplicates(before);
    const diag = buildPrepDiagnostic(ex, before, after.dataset, {
      operationLabel: "drop_duplicates",
    });
    expect(diag.before.rowCount).toBe(3);
    expect(diag.after.rowCount).toBe(2);
    expect(diag.deltaRows).toBe(-1);
    expect(diag.warning).toBe(P35_WARNING);
    expect(diag.stageLabel).toContain("drop_duplicates");
    const text = formatPrepDiagnostic(diag);
    expect(text).toContain("rows: 3 → 2");
    expect(text).toContain(P35_WARNING);
  });

  it("reports numeric summary changes after scaling", async () => {
    const before = await dsFrom("x\n10\n20\n30\n", "s");
    const col = before.columns[0]!;
    const scaled = await applyStandardScale(ex, before, col.meta.id);
    const diag = buildPrepDiagnostic(ex, before, scaled.dataset, {
      operationLabel: "standard",
      stageLabel: "preprocess:standard",
    });
    expect(diag.changedNumeric.length).toBeGreaterThan(0);
    expect(diag.changedNumeric[0]!.before?.mean).not.toBeNull();
    expect(snapshotStage(before).missingTotal).toBe(0);
  });
});

describe("F-36 profiling", () => {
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

  it("adjusted Fisher-Pearson matches known right-skew case", () => {
    const values = [1, 2, 2, 3, 10];
    const g1 = adjustedFisherPearsonSkewness(ex, values);
    expect(g1).not.toBeNull();
    expect(g1!).toBeGreaterThan(0);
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

  it("profile table chart exports CSV", async () => {
    const ds = await dsFrom("x,city\n1,A\n2,A\n3,B\n", "t");
    const chart = computeProfileTable(ex, ds);
    expect(chart.kind).toBe("profile_table");
    const csv = chartValuesToCsv(chart);
    expect(csv).toContain("sample_std");
    expect(csv).toContain("skewness");
  });
});

describe("F-36 correlation", () => {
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
    expect(averageRanks(ex, [10, 20, 20, 40])).toEqual([1, 2.5, 2.5, 4]);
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
    const csv = chartValuesToCsv(chart);
    expect(csv).toContain("pairwise_n");
    expect(csv).toContain("undefined_reason");
  });
});
