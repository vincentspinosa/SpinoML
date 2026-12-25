import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitLinearSvd,
  predictLinear,
  FACTORY_LINEAR_REGRESSION,
  FACTORY_RIDGE,
} from "../../../../src/engine/linear-api";
import { getAlgorithm, resolveAlgorithmParams } from "../../../../src/models/registry";
import "../../../../src/models/register-implemented";
import { listRegisteredAlgorithms, createEstimator } from "../../../../src/models/lifecycle";
import { rmse, r2 } from "../../../../src/engine/metrics-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

/** F-16 linear model prediction: abs 1e-8, rel 1e-7. */
function close(a: number, b: number, abs = 1e-8, rel = 1e-7): void {
  const tol = abs + rel * Math.abs(b);
  expect(Math.abs(a - b)).toBeLessThanOrEqual(tol);
}

describe("Linear Regression / Ridge (A-LR / A-RI)", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("registers linear_regression and ridge among implemented estimators", () => {
    const ids = listRegisteredAlgorithms();
    expect(ids).toContain("linear_regression");
    expect(ids).toContain("ridge");
    expect(createEstimator("linear_regression").id).toBe(
      "linear_regression",
    );
  });

  it("OLS recovers exact plane y = 2 + 3x", () => {
    const X = [0, 1, 2, 3, 4];
    const y = X.map((x) => 2 + 3 * x);
    const fit = fitLinearSvd(ex, X, y, 1, {
      fitIntercept: true,
      alpha: 0,
      tol: FACTORY_LINEAR_REGRESSION.tol,
    });
    close(fit.coef[0]!, 3);
    close(fit.intercept, 2);
    const pred = predictLinear(ex, X, fit.coef, fit.intercept);
    for (let i = 0; i < y.length; i++) close(pred[i]!, y[i]!);
    expect(r2(ex, y, pred).value).toBe(1);
  });

  it("OLS multi-feature with intercept", () => {
    // y = 1 + 2*x0 - x1
    const rows = [
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1],
      [2, 1],
      [2, 2],
    ];
    const X = rows.flat();
    const y = rows.map(([a, b]) => 1 + 2 * a! - b!);
    const fit = fitLinearSvd(ex, X, y, 2, { fitIntercept: true, alpha: 0 });
    close(fit.coef[0]!, 2);
    close(fit.coef[1]!, -1);
    close(fit.intercept, 1);
  });

  it("OLS without intercept through origin", () => {
    const X = [1, 2, 3];
    const y = [2, 4, 6];
    const fit = fitLinearSvd(ex, X, y, 1, { fitIntercept: false, alpha: 0 });
    close(fit.coef[0]!, 2);
    expect(fit.intercept).toBe(0);
  });

  it("Ridge shrinks coefficients vs OLS on collinear-ish data", () => {
    const X = [1, 2, 3, 4, 5, 6, 7, 8];
    const y = [1.1, 1.9, 3.2, 3.8, 5.1, 5.9, 7.2, 7.8];
    const ols = fitLinearSvd(ex, X, y, 1, { fitIntercept: true, alpha: 0 });
    const ridge = fitLinearSvd(ex, X, y, 1, {
      fitIntercept: true,
      alpha: FACTORY_RIDGE.alpha,
    });
    expect(Math.abs(ridge.coef[0]!)).toBeLessThan(Math.abs(ols.coef[0]!));
  });

  it("Ridge alpha=0 matches OLS within linear tolerance", () => {
    const X = [0, 1, 2, 3];
    const y = [1, 3, 5, 7];
    const ols = fitLinearSvd(ex, X, y, 1, { fitIntercept: true, alpha: 0 });
    const ridge0 = fitLinearSvd(ex, X, y, 1, { fitIntercept: true, alpha: 0 });
    close(ols.coef[0]!, ridge0.coef[0]!);
    close(ols.intercept, ridge0.intercept);
  });

  it("sample weights emphasize later points", () => {
    const X = [0, 1, 2];
    const y = [0, 0, 10];
    const unweighted = fitLinearSvd(ex, X, y, 1, {
      fitIntercept: true,
      alpha: 0,
    });
    const weighted = fitLinearSvd(ex, X, y, 1, {
      fitIntercept: true,
      alpha: 0,
      sampleWeights: [0.01, 0.01, 1],
    });
    // Weighted fit should pull toward the last point more.
    expect(weighted.coef[0]!).toBeGreaterThan(unweighted.coef[0]!);
  });

  it("registry spec fit then predict", () => {
    const spec = getAlgorithm("linear_regression");
    const X = [0, 1, 2, 3];
    const y = [1, 3, 5, 7];
    const fit = spec.fit(ex, { X, y, nFeatures: 1, nRows: 4, task: "regression" }, resolveAlgorithmParams(spec));
    const pred = spec.predict(ex, fit.state, X).predictions;
    close(rmse(ex, y, pred).value, 0, 1e-8, 1e-7);
  });

  it("Ridge spec uses factory alpha 1", () => {
    const spec = getAlgorithm("ridge");
    const p = resolveAlgorithmParams(spec);
    expect(p.alpha).toBe(1);
    const fit = spec.fit(ex, { X: [1, 2, 3, 4], y: [1, 2, 3, 4], nFeatures: 1, nRows: 4, task: "regression" }, p);
    expect((fit.state as { coef: number[] }).coef).toHaveLength(1);
  });

  it("refuses unknown parameters (no positive=true NNLS for OLS)", () => {
    expect(() => resolveAlgorithmParams(getAlgorithm("linear_regression"), { positive: true })).toThrow(/Unknown parameter/);
  });
});
