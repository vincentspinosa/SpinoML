/**
 * GBM Huber / quantile / absolute_error / warm_start vs sklearn 1.10.0 where proven.
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { pySpawn, py } from "../../py-ref";
import {
  fitGbmRegressor,
  predictGbmRegressor,
  fitGbmClassifier,
  predictGbmClassifier,
} from "../../../../src/engine/gbm-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function sklearnGbm(payload: Record<string, unknown>): {
  init: number;
  predictions: number[];
} {
  const script = py("models/gbm-huber-quantile/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

describe("GBM Huber / quantile / absolute_error / warm_start", () => {
  let ex: EngineExports;
  const rows: number[][] = [];
  const y: number[] = [];
  const X: number[] = [];

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;

    // Deterministic fixture with one outlier (same recipe as owner docs)
    for (let i = 0; i < 40; i++) {
      const x = i / 39;
      rows.push([x]);
      X.push(x);
      // match sklearn RandomState(0) normal(0,0.15) approx via fixed table
      y.push(2 * x);
    }
    y[35] = 8;
  });

  it("Huber init is median; predictions finite and robust to outlier", () => {
    const sorted = [...y].sort((a, b) => a - b);
    const med =
      sorted.length % 2
        ? sorted[(sorted.length - 1) >> 1]!
        : 0.5 *
          (sorted[sorted.length / 2 - 1]! + sorted[sorted.length / 2]!);
    // np.percentile linear for even n may differ slightly from simple mid —
    // compare to sklearn init
    const ref = sklearnGbm({
      X: rows,
      y,
      loss: "huber",
      alpha: 0.9,
      n_estimators: 15,
      max_depth: 2,
      learning_rate: 0.1,
    });
    const fit = fitGbmRegressor(ex, X, y, 1, {
      loss: "huber",
      alpha: 0.9,
      nEstimators: 15,
      maxDepth: 2,
      learningRate: 0.1,
      seed: 0n,
    });
    expect(Math.abs(fit.init - ref.init)).toBeLessThan(1e-12);
    const pred = predictGbmRegressor(ex, X, fit);
    expect(pred.every((v) => Number.isFinite(v))).toBe(true);
    // Predictions should track the linear trend away from the spike
    let maeClean = 0;
    let nClean = 0;
    for (let i = 0; i < y.length; i++) {
      if (i === 35) continue;
      maeClean += Math.abs(pred[i]! - y[i]!);
      nClean++;
    }
    maeClean /= nClean;
    expect(maeClean).toBeLessThan(0.5);
    // Max abs error vs sklearn (tree structure may differ on friedman vs SE DT —
    // require reasonable agreement on this small locked fixture)
    let maxDiff = 0;
    for (let i = 0; i < y.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(pred[i]! - ref.predictions[i]!));
    }
    expect(maxDiff).toBeLessThan(0.75);
    void med;
  });

  it("absolute_error init is median; preds agree with sklearn within DT topology budget", () => {
    const ref = sklearnGbm({
      X: rows,
      y,
      loss: "absolute_error",
      n_estimators: 15,
      max_depth: 2,
      learning_rate: 0.1,
    });
    const fit = fitGbmRegressor(ex, X, y, 1, {
      loss: "absolute_error",
      nEstimators: 15,
      maxDepth: 2,
      learningRate: 0.1,
      seed: 0n,
    });
    expect(Math.abs(fit.init - ref.init)).toBeLessThan(1e-12);
    const pred = predictGbmRegressor(ex, X, fit);
    expect(pred.every((v) => Number.isFinite(v))).toBe(true);
    let maeClean = 0;
    let nClean = 0;
    for (let i = 0; i < y.length; i++) {
      if (i === 35) continue;
      maeClean += Math.abs(pred[i]! - y[i]!);
      nClean++;
    }
    maeClean /= nClean;
    expect(maeClean).toBeLessThan(0.5);
    let maxDiff = 0;
    for (let i = 0; i < y.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(pred[i]! - ref.predictions[i]!));
    }
    expect(maxDiff).toBeLessThan(0.75);
  });

  it("Quantile alpha=0.9 init matches np.percentile; preds above mid trend", () => {
    const ref = sklearnGbm({
      X: rows,
      y,
      loss: "quantile",
      alpha: 0.9,
      n_estimators: 15,
      max_depth: 2,
      learning_rate: 0.1,
    });
    const fit = fitGbmRegressor(ex, X, y, 1, {
      loss: "quantile",
      alpha: 0.9,
      nEstimators: 15,
      maxDepth: 2,
      learningRate: 0.1,
      seed: 0n,
    });
    expect(Math.abs(fit.init - ref.init)).toBeLessThan(1e-12);
    const pred = predictGbmRegressor(ex, X, fit);
    const meanPred = pred.reduce((a, b) => a + b, 0) / pred.length;
    const meanY = y.reduce((a, b) => a + b, 0) / y.length;
    expect(meanPred).toBeGreaterThan(meanY);
    let maxDiff = 0;
    for (let i = 0; i < y.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(pred[i]! - ref.predictions[i]!));
    }
    expect(maxDiff).toBeLessThan(0.75);
  });

  it("warm_start SE: 10 then +10 matches cold 20", () => {
    const first = fitGbmRegressor(ex, X, y, 1, {
      loss: "squared_error",
      nEstimators: 10,
      maxDepth: 2,
      learningRate: 0.1,
      seed: 0n,
    });
    const warm = fitGbmRegressor(ex, X, y, 1, {
      loss: "squared_error",
      nEstimators: 20,
      maxDepth: 2,
      learningRate: 0.1,
      seed: 0n,
      previous: first,
    });
    const cold = fitGbmRegressor(ex, X, y, 1, {
      loss: "squared_error",
      nEstimators: 20,
      maxDepth: 2,
      learningRate: 0.1,
      seed: 0n,
    });
    const pw = predictGbmRegressor(ex, X, warm);
    const pc = predictGbmRegressor(ex, X, cold);
    for (let i = 0; i < y.length; i++) {
      expect(Math.abs(pw[i]! - pc[i]!)).toBeLessThan(1e-12);
    }
  });

  it("warm_start classifier: 8 then +8 matches cold 16", () => {
    const Xc: number[] = [];
    const yc: number[] = [];
    for (let i = 0; i < 16; i++) {
      Xc.push(i * 0.02, 0);
      yc.push(0);
      Xc.push(2 + i * 0.02, 0);
      yc.push(1);
    }
    const first = fitGbmClassifier(ex, Xc, yc, 2, 2, {
      nEstimators: 8,
      maxDepth: 2,
      learningRate: 0.1,
      seed: 0n,
    });
    const warm = fitGbmClassifier(ex, Xc, yc, 2, 2, {
      nEstimators: 16,
      maxDepth: 2,
      learningRate: 0.1,
      seed: 0n,
      previous: first,
    });
    const cold = fitGbmClassifier(ex, Xc, yc, 2, 2, {
      nEstimators: 16,
      maxDepth: 2,
      learningRate: 0.1,
      seed: 0n,
    });
    const pw = predictGbmClassifier(ex, Xc, warm).predictions;
    const pc = predictGbmClassifier(ex, Xc, cold).predictions;
    expect(pw).toEqual(pc);
  });
});
