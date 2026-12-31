import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitMlp,
  predictMlp,
} from "../../../../src/engine/mlp-api";
import "../../../../src/models/register-implemented";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("MLP", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("regression MLP learns y ≈ 2x", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 40; i++) {
      const x0 = i / 39;
      X.push(x0);
      y.push(2 * x0);
    }
    const fit = fitMlp(ex, X, y, 1, "regression", {
      hiddenLayers: [8, 4],
      epochs: 80,
      batchSize: 8,
      learningRate: 0.05,
      optimizer: "adam",
      shuffle: true,
    });
    expect(fit.finalLoss).toBeLessThan(0.05);
    const { predictions } = predictMlp(ex, [0, 0.5, 1], fit);
    expect(Math.abs(predictions[0]!)).toBeLessThan(0.25);
    expect(Math.abs(predictions[1]! - 1)).toBeLessThan(0.25);
    expect(Math.abs(predictions[2]! - 2)).toBeLessThan(0.35);
  });

  it("binary MLP separates two classes", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 30; i++) {
      X.push(i * 0.03);
      y.push(0);
      X.push(2 + i * 0.03);
      y.push(1);
    }
    const fit = fitMlp(ex, X, y, 1, "binary", {
      hiddenLayers: [8],
      epochs: 60,
      batchSize: 10,
      learningRate: 0.05,
    });
    const { predictions } = predictMlp(ex, [0.1, 2.5], fit);
    expect(predictions[0]).toBe(0);
    expect(predictions[1]).toBe(1);
  });

  it("multiclass MLP argmax on three blobs", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 20; i++) {
      X.push(i * 0.02);
      y.push(0);
      X.push(3 + i * 0.02);
      y.push(1);
      X.push(6 + i * 0.02);
      y.push(2);
    }
    const fit = fitMlp(ex, X, y, 1, "multiclass", {
      hiddenLayers: [16, 8],
      epochs: 100,
      batchSize: 12,
      learningRate: 0.05,
    });
    const { predictions } = predictMlp(ex, [0.05, 3.1, 6.1], fit);
    expect(predictions[0]).toBe(0);
    expect(predictions[1]).toBe(1);
    expect(predictions[2]).toBe(2);
  });
});
