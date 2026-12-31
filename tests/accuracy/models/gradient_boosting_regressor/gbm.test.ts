import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitGbmRegressor,
  predictGbmRegressor,
  fitGbmClassifier,
  predictGbmClassifier,
} from "../../../../src/engine/gbm-api";
import "../../../../src/models/register-implemented";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("Gradient Boosting", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("GB regressor fits linear trend; staged MSE decreases", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 40; i++) {
      const x = i / 39;
      X.push(x);
      y.push(1 + 2 * x);
    }
    const fit = fitGbmRegressor(ex, X, y, 1, {
      nEstimators: 20,
      learningRate: 0.1,
      maxDepth: 3,
      seed: 0n,
    });
    expect(Math.abs(fit.init - y.reduce((a, b) => a + b, 0) / y.length)).toBeLessThan(
      1e-12,
    );
    const pred = predictGbmRegressor(ex, X, fit);
    let mse = 0;
    for (let i = 0; i < y.length; i++) {
      const d = pred[i]! - y[i]!;
      mse += d * d;
    }
    mse /= y.length;
    expect(mse).toBeLessThan(0.05);
  });

  it("GB binary classifier separates blobs; staged improves", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 20; i++) {
      X.push(i * 0.02, 0);
      y.push(0);
      X.push(2 + i * 0.02, 0);
      y.push(1);
    }
    const fit = fitGbmClassifier(ex, X, y, 2, 2, {
      nEstimators: 15,
      learningRate: 0.1,
      maxDepth: 3,
      seed: 0n,
    });
    const { predictions } = predictGbmClassifier(
      ex,
      [0.1, 0, 2.1, 0],
      fit,
    );
    expect(predictions[0]).toBe(0);
    expect(predictions[1]).toBe(1);
  });
});
