import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  silhouette,
  calinskiHarabasz,
  daviesBouldin,
  adjustedRandIndex,
  nmiArithmetic,
  homogeneity,
  completeness,
  vMeasure,
  fowlkesMallows,
  pcaMetrics,
  anomalyMetrics,
} from "../../../../src/engine/metrics-unsup-api";
import { MetricUndefinedError } from "../../../../src/engine/metrics-api";
import {
  canRedo,
  canUndo,
  commitHistory,
  createDatasetHistory,
  FACTORY_HISTORY_LIMIT,
  redoHistory,
  undoHistory,
} from "../../../../src/preprocessing/history";
import { createDataset } from "../../../../src/dataset/canonical";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function close(a: number, b: number, abs = 1e-10, rel = 1e-9): void {
  const tol = abs + rel * Math.abs(b);
  expect(Math.abs(a - b)).toBeLessThanOrEqual(tol);
}

describe("MET-06 clustering metrics", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("silhouette / CH / DB on two well-separated blobs", () => {
    // 4 points, 2 clusters
    const X = [
      0, 0, 0, 0.1, 0.1, 0, 0, 0.1, // cluster 0
      10, 10, 10, 10.1, 10.1, 10, 10, 10.1, // cluster 1
    ];
    const labels = [0, 0, 0, 0, 1, 1, 1, 1];
    const s = silhouette(ex, X, labels, 2);
    expect(s.value).toBeGreaterThan(0.5);
    expect(s.noiseExcluded).toBe(0);
    const ch = calinskiHarabasz(ex, X, labels, 2);
    expect(ch.value).toBeGreaterThan(1);
    const db = daviesBouldin(ex, X, labels, 2);
    expect(db.value).toBeGreaterThan(0);
    expect(db.value).toBeLessThan(1);
  });

  it("silhouette undefined for one cluster", () => {
    const X = [0, 0, 1, 1, 2, 2];
    expect(() => silhouette(ex, X, [0, 0, 0], 2)).toThrow(MetricUndefinedError);
  });

  it("external metrics: perfect agreement", () => {
    const y = [0, 0, 1, 1, 2, 2];
    const p = [0, 0, 1, 1, 2, 2];
    close(adjustedRandIndex(ex, y, p), 1);
    close(nmiArithmetic(ex, y, p), 1);
    close(homogeneity(ex, y, p), 1);
    close(completeness(ex, y, p), 1);
    close(vMeasure(ex, y, p), 1);
    close(fowlkesMallows(ex, y, p), 1);
  });

  it("excludes noise from silhouette count", () => {
    const X = [0, 0, 0.1, 0, 10, 10, 10.1, 10, 5, 5];
    const labels = [0, 0, 1, 1, -1];
    const s = silhouette(ex, X, labels, 2, -1);
    expect(s.noiseExcluded).toBe(1);
    expect(Number.isFinite(s.value)).toBe(true);
  });
});

describe("MET-07 PCA metrics", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("cumulative EV and reconstruction MSE", () => {
    const X: number[] = [];
    for (let i = 0; i < 20; i++) {
      X.push(i, 2 * i + 0.01 * i);
    }
    const m = pcaMetrics(ex, X, 2, { mode: "all" });
    expect(m.cumulativeExplainedVariance.length).toBe(m.explainedVarianceRatio.length);
    const last = m.cumulativeExplainedVariance[m.cumulativeExplainedVariance.length - 1]!;
    close(last, 1, 1e-8, 1e-7);
    expect(m.reconstructionMse).toBeGreaterThanOrEqual(0);
    expect(m.trustworthiness).toBeNull();
  });
});

describe("MET-08 anomaly metrics", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("without labels returns counts only", () => {
    const r = anomalyMetrics(ex, [0.1, 0.9, 0.2], { threshold: 0.5 });
    expect(r.hasLabels).toBe(false);
    expect(r.precision).toBeNull();
    expect(r.nOutlierPred).toBe(1);
  });

  it("with labels computes P/R/F1", () => {
    const scores = [0.1, 0.2, 0.9, 0.95];
    const labels = [0, 0, 1, 1];
    const r = anomalyMetrics(ex, scores, {
      labels,
      predictions: [0, 0, 1, 1],
    });
    expect(r.hasLabels).toBe(true);
    expect(r.precision).toBe(1);
    expect(r.recall).toBe(1);
    expect(r.f1).toBe(1);
    expect(r.rocAuc).toBeGreaterThan(0.9);
    expect(r.averagePrecision).toBeGreaterThan(0.9);
  });
});

describe("F-34 undo/redo history", () => {
  it("keeps last 50 and restores datasets", async () => {
    expect(FACTORY_HISTORY_LIMIT).toBe(50);
    const h = createDatasetHistory(null);
    const mk = async (v: number) =>
      createDataset({
        id: "h",
        rowCount: 1,
        version: v,
        columns: [
          {
            meta: {
              id: "c0",
              name: "x",
              storedType: "Float",
              identifierLike: false,
            },
            valid: [true],
            values: [v],
          },
        ],
      });
    const d0 = await mk(1);
    commitHistory(h, d0, "import");
    expect(h.past).toHaveLength(1);
    const d1 = await mk(2);
    commitHistory(h, d1, "scale");
    const d2 = await mk(3);
    commitHistory(h, d2, "impute");
    expect(canUndo(h)).toBe(true);
    const back = undoHistory(h)!;
    expect(back.version).toBe(2);
    expect(canRedo(h)).toBe(true);
    const fwd = redoHistory(h)!;
    expect(fwd.version).toBe(3);
    // Cap at 50
    for (let i = 0; i < 60; i++) {
      commitHistory(h, await mk(10 + i), `op${i}`);
    }
    expect(h.past.length).toBeLessThanOrEqual(FACTORY_HISTORY_LIMIT);
  });
});
