import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitLasso,
  fitElasticNet,
  predictEnet,
} from "../../../../src/engine/enet-api";
import { fitLogistic, predictLogistic } from "../../../../src/engine/logistic-api";
import { listRegisteredAlgorithms } from "../../../../src/models/lifecycle";
import "../../../../src/models/register-implemented";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("Lasso, Elastic Net, Logistic", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("registers lasso, elastic_net, logistic_regression", () => {
    const ids = listRegisteredAlgorithms();
    expect(ids).toContain("lasso");
    expect(ids).toContain("elastic_net");
    expect(ids).toContain("logistic_regression");
  });

  it("Lasso CD sparsifies irrelevant feature", () => {
    // y ≈ 3 x0; x1 noise
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 40; i++) {
      const x0 = i / 39;
      const x1 = ((i * 17) % 10) / 10;
      X.push(x0, x1);
      y.push(3 * x0 + 0.01 * (i % 3));
    }
    const fit = fitLasso(ex, X, y, 2, {
      alpha: 0.05,
      fitIntercept: true,
      maxIter: 2000,
      tol: 1e-4,
    });
    expect(Math.abs(fit.coef[0]!)).toBeGreaterThan(Math.abs(fit.coef[1]!));
    expect(Number.isFinite(fit.dualGap)).toBe(true);
    const pred = predictEnet(ex, X, fit);
    let mse = 0;
    for (let i = 0; i < y.length; i++) mse += (pred[i]! - y[i]!) ** 2;
    mse /= y.length;
    expect(mse).toBeLessThan(0.5);
  });

  it("Elastic Net with l1_ratio=1 matches Lasso path qualitatively", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 30; i++) {
      X.push(i / 29, ((i * 3) % 7) / 7);
      y.push(2 * (i / 29));
    }
    const las = fitLasso(ex, X, y, 2, { alpha: 0.1 });
    const en = fitElasticNet(ex, X, y, 2, { alpha: 0.1, l1Ratio: 1 });
    expect(Math.abs(las.coef[0]! - en.coef[0]!)).toBeLessThan(1e-6);
    expect(Math.abs(las.coef[1]! - en.coef[1]!)).toBeLessThan(1e-6);
  });

  it("Logistic binary separates two classes", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 25; i++) {
      X.push(i * 0.04, 0);
      y.push(0);
      X.push(2 + i * 0.04, 0);
      y.push(1);
    }
    const fit = fitLogistic(ex, X, y, 2, 2, {
      C: 1.0,
      maxIter: 50,
      tol: 1e-4,
    });
    expect(fit.binary).toBe(true);
    const { predictions } = predictLogistic(ex, [0.1, 0, 2.2, 0], fit);
    expect(predictions[0]).toBe(0);
    expect(predictions[1]).toBe(1);
  });

  it("Logistic OVR three-class argmax", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 12; i++) {
      X.push(i * 0.02, 0);
      y.push(0);
      X.push(3 + i * 0.02, 0);
      y.push(1);
      X.push(6 + i * 0.02, 0);
      y.push(2);
    }
    const fit = fitLogistic(ex, X, y, 2, 3, { C: 1.0, maxIter: 80 });
    expect(fit.binary).toBe(false);
    const { predictions } = predictLogistic(
      ex,
      [0.05, 0, 3.1, 0, 6.1, 0],
      fit,
    );
    expect(predictions[0]).toBe(0);
    expect(predictions[1]).toBe(1);
    expect(predictions[2]).toBe(2);
  });
});
