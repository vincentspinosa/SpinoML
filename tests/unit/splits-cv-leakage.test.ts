import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { commitScan } from "../../src/preprocessing/import/commit";
import {
  splitTrainTest,
  splitTrainValTest,
  splitTemporal,
  splitByGroup,
  kFold,
  stratifiedKFold,
  groupKFold,
  timeSeriesSplit,
  fitStandardLeakSafe,
  fitImputeLeakSafe,
  transformWithFitted,
  fitTransformFoldStandard,
  LeakageBlockedError,
  FACTORY_TRAIN_TEST,
  FACTORY_CV_FOLDS,
  stratifiedAllocation,
} from "../../src/preprocessing/splits";
import { addRowAlignedGroupStats } from "../../src/preprocessing/ops/group-stats";
import { fitStandard } from "../../src/engine/preprocess-api";
import { createDataset } from "../../src/dataset/canonical";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

async function dsFromCsv(text: string, id: string) {
  const scan = scanDataset(text, { separator: ",", header: "present" });
  const result = await commitScan(scan, {
    datasetId: id,
    raggedPolicy: "reject",
    idColumnPolicy: "do_not_delete",
  });
  if (!result.ok) throw new Error(result.errors.join("; "));
  return result.dataset;
}

describe("splits / CV / leakage / group stats", () => {
  let exports: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    exports = status.exports;
  });

  it("train/test factory 0.8/0.2 is deterministic on seed 0", async () => {
    const ds = await dsFromCsv(
      "x\n" + Array.from({ length: 20 }, (_, i) => `${i}`).join("\n") + "\n",
      "S",
    );
    const a = splitTrainTest(exports, ds);
    const b = splitTrainTest(exports, ds);
    expect(a.partitions[0]!.rowIndices).toEqual(b.partitions[0]!.rowIndices);
    expect(a.partitions[0]!.rowIndices).toHaveLength(16);
    expect(a.partitions[1]!.rowIndices).toHaveLength(4);
    expect(FACTORY_TRAIN_TEST.train).toBe(0.8);
  });

  it("train/val/test factory 0.6/0.2/0.2", async () => {
    const ds = await dsFromCsv(
      "x\n" + Array.from({ length: 10 }, (_, i) => `${i}`).join("\n") + "\n",
      "TVT",
    );
    const r = splitTrainValTest(exports, ds);
    expect(r.partitions.map((p) => p.name)).toEqual([
      "train",
      "validation",
      "test",
    ]);
    const sizes = r.partitions.map((p) => p.rowIndices.length);
    expect(sizes.reduce((a, b) => a + b, 0)).toBe(10);
    expect(sizes[0]).toBe(6);
  });

  it("temporal split never shuffles and respects time order", async () => {
    const ds = await dsFromCsv("t,x\n3,a\n1,b\n2,c\n", "T");
    const r = splitTemporal(ds, "t", { train: 0.67, test: 0.33 });
    const train = r.partitions[0]!.rowIndices;
    const test = r.partitions[1]!.rowIndices;
    const tCol = ds.columns.find((c) => c.meta.name === "t")!;
    const trainTimes = train.map((i) => Number(tCol.values[i]));
    const testTimes = test.map((i) => Number(tCol.values[i]));
    expect(Math.max(...trainTimes)).toBeLessThanOrEqual(Math.min(...testTimes));
    expect(r.shuffle).toBe(false);
  });

  it("group split keeps groups intact", async () => {
    const ds = await dsFromCsv("g,x\na,1\na,2\nb,3\nb,4\nc,5\nc,6\n", "G");
    const r = splitByGroup(exports, ds, "g", { train: 0.5, test: 0.5 });
    const gCol = ds.columns.find((c) => c.meta.name === "g")!;
    const trainGroups = new Set(
      r.partitions[0]!.rowIndices.map((i) => String(gCol.values[i])),
    );
    const testGroups = new Set(
      r.partitions[1]!.rowIndices.map((i) => String(gCol.values[i])),
    );
    for (const g of trainGroups) expect(testGroups.has(g)).toBe(false);
  });

  it("k-fold factory 5 folds uses fold PRNG stream deterministically", async () => {
    const ds = await dsFromCsv(
      "x\n" + Array.from({ length: 20 }, (_, i) => `${i}`).join("\n") + "\n",
      "KF",
    );
    const a = kFold(exports, ds);
    const b = kFold(exports, ds);
    expect(a.nFolds).toBe(FACTORY_CV_FOLDS);
    expect(a.folds).toHaveLength(5);
    expect(a.folds[0]!.trainIndices).toEqual(b.folds[0]!.trainIndices);
    const all = new Set<number>();
    for (const f of a.folds) {
      expect(
        new Set([...f.trainIndices, ...f.testIndices]).size,
      ).toBe(20);
      for (const i of f.testIndices) all.add(i);
    }
    expect(all.size).toBe(20);
  });

  it("stratified allocation: exact totals, ≥1 per class per partition, near-ideal cells", () => {
    // 3 classes (90 / 7 / 3 rows), 70/15/15 → totals 70/15/15.
    const alloc = stratifiedAllocation([90, 7, 3], [0.7, 0.15, 0.15]);
    expect(alloc.map((r) => r.reduce((a, b) => a + b, 0))).toEqual([90, 7, 3]);
    expect([0, 1, 2].map((p) => alloc.reduce((a, r) => a + r[p]!, 0))).toEqual([70, 15, 15]);
    for (const row of alloc) for (const v of row) expect(v).toBeGreaterThanOrEqual(1);
    // The big class stays within 1 of its ideal share.
    [63, 13.5, 13.5].forEach((ideal, p) =>
      expect(Math.abs(alloc[0]![p]! - ideal)).toBeLessThanOrEqual(1.5),
    );
    // Class smaller than the number of partitions: no forced minimum, sums still exact.
    const small = stratifiedAllocation([10, 2], [0.6, 0.2, 0.2]);
    expect(small.map((r) => r.reduce((a, b) => a + b, 0))).toEqual([10, 2]);
    expect([0, 1, 2].map((p) => small.reduce((a, r) => a + r[p]!, 0))).toEqual([7, 3, 2]);
  });

  it("stratified train/test: totals match unstratified, partitions not ordered by class", async () => {
    const rows = Array.from({ length: 40 }, (_, i) => `${i},${i % 4 === 0 ? "a" : "b"}`);
    const ds = await dsFromCsv("x,y\n" + rows.join("\n") + "\n", "STRAT");
    const strat = splitTrainTest(exports, ds, { stratifyColumn: "y" });
    const plain = splitTrainTest(exports, ds);
    expect(strat.partitions.map((p) => p.rowIndices.length)).toEqual(
      plain.partitions.map((p) => p.rowIndices.length),
    );
    const y = (i: number) => (i % 4 === 0 ? "a" : "b");
    const train = strat.partitions[0]!.rowIndices;
    expect(train.filter((i) => y(i) === "a").length).toBe(8); // 10 × 0.8
    // Not a block of "a" followed by a block of "b".
    const firstB = train.findIndex((i) => y(i) === "b");
    const lastA = train.map(y).lastIndexOf("a");
    expect(lastA).toBeGreaterThan(firstB);
    // Every row exactly once.
    const all = strat.partitions.flatMap((p) => p.rowIndices).sort((a, b) => a - b);
    expect(all).toEqual(Array.from({ length: 40 }, (_, i) => i));
  });

  it("stratified k-fold errors when a class is too small", async () => {
    const ds = await dsFromCsv("y,x\na,1\na,2\nb,3\n", "SK");
    expect(() =>
      stratifiedKFold(exports, ds, { stratifyColumn: "y", nFolds: 3 }),
    ).toThrow(/Class/);
  });

  it("group k-fold keeps groups out of both train and test", async () => {
    const rows = ["g,x"];
    for (const g of ["a", "b", "c", "d", "e"]) {
      rows.push(`${g},1`);
      rows.push(`${g},2`);
    }
    const ds = await dsFromCsv(rows.join("\n") + "\n", "GK");
    const r = groupKFold(exports, ds, { groupColumn: "g" });
    const gCol = ds.columns.find((c) => c.meta.name === "g")!;
    for (const fold of r.folds) {
      const tr = new Set(
        fold.trainIndices.map((i) => String(gCol.values[i])),
      );
      const te = new Set(fold.testIndices.map((i) => String(gCol.values[i])));
      for (const g of te) expect(tr.has(g)).toBe(false);
    }
  });

  it("time-series split is expanding and ordered", async () => {
    const ds = await dsFromCsv(
      "t,x\n" +
        Array.from({ length: 12 }, (_, i) => `${i},${i}`).join("\n") +
        "\n",
      "TS",
    );
    const r = timeSeriesSplit(ds, { nFolds: 3, timeColumn: "t" });
    expect(r.shuffle).toBe(false);
    expect(r.folds).toHaveLength(3);
    for (const f of r.folds) {
      expect(Math.max(...f.trainIndices)).toBeLessThan(Math.min(...f.testIndices));
    }
    expect(r.folds[0]!.trainIndices.length).toBeLessThan(
      r.folds[2]!.trainIndices.length,
    );
  });

  it("blocks predictive fit without train indices", async () => {
    const ds = await dsFromCsv("x\n1\n2\n3\n", "L0");
    expect(() =>
      fitStandardLeakSafe(exports, ds, "x", { mode: "predictive" }),
    ).toThrow(LeakageBlockedError);
  });

  it("blocks fit labeled as validation/test", async () => {
    const ds = await dsFromCsv("x\n1\n2\n3\n", "L1");
    expect(() =>
      fitStandardLeakSafe(exports, ds, "x", {
        mode: "predictive",
        fitRowIndices: [0, 1],
        fitPartitionLabels: ["validation"],
      }),
    ).toThrow(LeakageBlockedError);
  });

  it("leakage-safe standard fit uses train rows only", async () => {
    const ds = await dsFromCsv("x\n0\n0\n0\n10\n", "L2");
    const train = [0, 1, 2];
    const fitted = fitStandardLeakSafe(exports, ds, "x", {
      mode: "predictive",
      fitRowIndices: train,
      fitPartitionLabels: ["train"],
    });
    // Mean of train is 0; pop std 0 → constant warning path.
    expect(fitted.params[0]).toBe(0);
    expect(fitted.constant).toBe(true);

    const leaky = fitStandard(
      exports,
      [0, 0, 0, 10],
      [true, true, true, true],
    );
    expect(leaky.params[0]).not.toBe(0);

    const out = transformWithFitted(exports, ds, fitted);
    expect(out.values[3]).toBe(10); // constant feature left as (x-0)/0 policy in Wasm
  });

  it("impute fit on train does not see test missing fill from test values", async () => {
    const ds = await createDataset({
      id: "L3",
      rowCount: 4,
      columns: [
        {
          meta: {
            id: "c0001",
            name: "x",
            storedType: "Float",
            identifierLike: false,
          },
          valid: [true, true, false, true],
          values: [1, 3, 0, 100],
        },
      ],
    });
    const fitted = fitImputeLeakSafe(exports, ds, "x", "mean", {
      mode: "predictive",
      fitRowIndices: [0, 1],
      fitPartitionLabels: ["train"],
    });
    expect(fitted.params[0]).toBe(2);
    const out = transformWithFitted(exports, ds, fitted);
    expect(out.values[2]).toBe(2);
    expect(out.values[3]).toBe(100);
  });

  it("CV fold fit-transform refits inside the fold", async () => {
    const ds = await dsFromCsv(
      "x\n" + Array.from({ length: 10 }, (_, i) => `${i}`).join("\n") + "\n",
      "L4",
    );
    const cv = kFold(exports, ds, { nFolds: 5, shuffle: false });
    const a = fitTransformFoldStandard(
      exports,
      ds,
      "x",
      cv.folds[0]!.trainIndices,
    );
    const b = fitTransformFoldStandard(
      exports,
      ds,
      "x",
      cv.folds[1]!.trainIndices,
    );
    expect(a.fitted.params[0]).not.toBe(b.fitted.params[0]);
  });

  it("row-aligned group mean preserves row count", async () => {
    const ds = await dsFromCsv("g,x\na,1\na,3\nb,10\n", "GS");
    const out = await addRowAlignedGroupStats(
      ds,
      {
        keys: ["g"],
        stats: [
          { column: "x", op: "mean", as: "x_gmean" },
          { column: "*", op: "count", as: "g_n" },
        ],
      },
      exports,
    );
    expect(out.rowIds).toHaveLength(3);
    const mean = out.columns.find((c) => c.meta.name === "x_gmean")!;
    expect(mean.values[0]).toBe(2);
    expect(mean.values[1]).toBe(2);
    expect(mean.values[2]).toBe(10);
    const n = out.columns.find((c) => c.meta.name === "g_n")!;
    expect(n.values[0]).toBe(2);
    expect(n.values[2]).toBe(1);
  });
});
