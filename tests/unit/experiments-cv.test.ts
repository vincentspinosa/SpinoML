import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { createDataset } from "../../src/dataset/canonical";
import {
  addSnapshot,
  compareExperiments,
  createExperimentStore,
  factoryCvConfig,
  runLeakSafeCv,
  summarizeCvScores,
} from "../../src/experiments";
import { FACTORY_CV_FOLDS } from "../../src/preprocessing/splits";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

describe("experiments immutability + MET-13", () => {
  it("freezes snapshots and blocks incompatible compares", () => {
    const store = createExperimentStore();
    const base = {
      algorithmId: "linear_regression",
      featureNames: ["x"],
      targetName: "y",
      seed: "0",
      splitKind: "train_test",
      datasetFingerprint: "abc",
      nTrain: 8,
      nEval: 2,
      evalRowIds: ["r000000001", "r000000002"],
      metricKind: "regression" as const,
      metricSettings: { primary: "rmse", higherBetter: false },
      labelMapping: null,
      positiveLabel: null,
      metrics: { primaryValue: 1.2, rows: [{ name: "rmse", value: 1.2 }] },
      cvSummary: null,
      notes: "a",
    };
    const a = addSnapshot(store, base);
    const b = addSnapshot(store, {
      ...base,
      algorithmId: "ridge",
      seed: "1",
      metrics: { primaryValue: 1.1, rows: [{ name: "rmse", value: 1.1 }] },
      notes: "b",
    });
    expect(() => {
      (a as { notes: string }).notes = "mutated";
    }).toThrow();

    const ok = compareExperiments(a, b);
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.differences.some((d) => d.field === "algorithmId")).toBe(true);
      expect(ok.differences.some((d) => d.field === "seed")).toBe(true);
    }

    const blocked = compareExperiments(
      a,
      addSnapshot(store, {
        ...base,
        evalRowIds: ["r000000001", "r000000099"],
      }),
    );
    expect(blocked.ok).toBe(false);
    if (!blocked.ok) expect(blocked.reason).toMatch(/row ids/i);
  });
});

describe("MET-14 CV summaries + F-47 leakage-safe run", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("sample std uses divisor n-1; undefined below 2 successes", () => {
    const one = summarizeCvScores(ex, {
      kind: "kfold",
      nFolds: 5,
      nRepeats: 1,
      seed: "0",
      shuffle: true,
      primary: "rmse",
      foldScores: [
        { repeat: 0, fold: 0, value: 1 },
        { repeat: 0, fold: 1, error: "boom" },
      ],
    });
    expect(one.mean).toBe(1);
    expect(one.sampleStd).toBeNull();
    expect(one.failedFolds).toHaveLength(1);

    const two = summarizeCvScores(ex, {
      kind: "kfold",
      nFolds: 5,
      nRepeats: 1,
      seed: "0",
      shuffle: true,
      primary: "rmse",
      foldScores: [
        { repeat: 0, fold: 0, value: 1 },
        { repeat: 0, fold: 1, value: 3 },
      ],
    });
    expect(two.mean).toBe(2);
    expect(two.sampleStd).toBeCloseTo(Math.SQRT2, 12);
  });

  it("runs leakage-safe k-fold with factory folds", async () => {
    const n = 20;
    const ds = await createDataset({
      id: "cv",
      rowCount: n,
      columns: [
        {
          meta: {
            id: "c0",
            name: "x",
            storedType: "Float",
            identifierLike: false,
          },
          valid: Array.from({ length: n }, () => true),
          values: Array.from({ length: n }, (_, i) => i),
        },
        {
          meta: {
            id: "c1",
            name: "y",
            storedType: "Float",
            identifierLike: false,
          },
          valid: Array.from({ length: n }, () => true),
          values: Array.from({ length: n }, (_, i) => 2 * i + 1),
        },
      ],
    });
    const { summary, cv } = runLeakSafeCv(
      ex,
      ds,
      factoryCvConfig({
        kind: "kfold",
        algorithmId: "linear_regression",
        featureRefs: ["x"],
        targetRef: "y",
      }),
    );
    expect(FACTORY_CV_FOLDS).toBe(5);
    expect(cv.nFolds).toBe(5);
    expect(summary.successfulValues.length).toBe(5);
    expect(summary.mean).not.toBeNull();
    expect(summary.sampleStd).not.toBeNull();
  });
});
