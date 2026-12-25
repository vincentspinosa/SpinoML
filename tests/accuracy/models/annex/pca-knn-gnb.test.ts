import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitPca,
  transformPca,
  inverseTransformPca,
} from "../../../../src/engine/pca-api";
import { knnRegressPredict, knnClassifyPredict } from "../../../../src/engine/knn-api";
import { fitGaussianNb, predictGaussianNb } from "../../../../src/engine/gnb-api";
import "../../../../src/models/register-implemented";
import { listRegisteredAlgorithms } from "../../../../src/models/lifecycle";
import { accuracy } from "../../../../src/engine/metrics-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function close(a: number, b: number, abs = 1e-7, rel = 1e-6): void {
  const tol = abs + rel * Math.abs(b);
  expect(Math.abs(a - b)).toBeLessThanOrEqual(tol);
}

describe("PCA / KNN / Gaussian NB", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("registers pca, knn_*, gaussian_nb alongside linear models", () => {
    expect(listRegisteredAlgorithms()).toEqual([
      "agglomerative",
      "calibrated",
      "dbscan",
      "decision_tree_classifier",
      "decision_tree_regressor",
      "elastic_net",
      "gaussian_mixture",
      "gaussian_nb",
      "gradient_boosting_classifier",
      "gradient_boosting_regressor",
      "isolation_forest",
      "kmeans",
      "knn_classifier",
      "knn_regressor",
      "lasso",
      "linear_regression",
      "logistic_regression",
      "mlp",
      "pca",
      "random_forest_classifier",
      "random_forest_regressor",
      "ridge",
      "svc",
      "svr",
    ]);
  });

  it("PCA: first component aligns with dominant axis; reconstruction exact at full rank", () => {
    // Points along y ≈ 2x with small noise-free spread on that line
    const rows = [
      [0, 0],
      [1, 2],
      [2, 4],
      [3, 6],
      [4, 8],
    ];
    const X = rows.flat();
    const fit = fitPca(ex, X, 2, { mode: "all" });
    expect(fit.nComponents).toBe(2);
    // First component should be roughly proportional to [1,2] / norm
    const c0 = [fit.components[0]!, fit.components[1]!];
    const nrm = Math.hypot(c0[0]!, c0[1]!);
    close(nrm, 1, 1e-6, 1e-6);
    // Explained variance ratios sum to 1
    const sumR = fit.explainedVarianceRatio.reduce((a, b) => a + b, 0);
    close(sumR, 1, 1e-9, 1e-9);
    // Nearly all variance on first component for collinear data
    expect(fit.explainedVarianceRatio[0]!).toBeGreaterThan(0.999);

    const scores = transformPca(ex, X, fit, false);
    const back = inverseTransformPca(ex, scores, fit, false);
    for (let i = 0; i < X.length; i++) close(back[i]!, X[i]!, 1e-7, 1e-6);
  });

  it("PCA variance fraction selects enough components", () => {
    const X = [0, 0, 1, 0, 0, 1, 1, 1, 2, 1, 1, 2].flat();
    // 6×2
    const fit = fitPca(ex, X, 2, { mode: "variance_fraction", fraction: 0.5 });
    expect(fit.nComponents).toBeGreaterThanOrEqual(1);
    expect(fit.nComponents).toBeLessThanOrEqual(2);
  });

  it("KNN regressor: k=1 returns nearest neighbor target", () => {
    const Xtrain = [0, 0, 1, 0, 0, 1];
    const y = [10, 20, 30];
    const Xq = [0.1, 0.1]; // nearest to (0,0)
    const pred = knnRegressPredict(ex, Xtrain, y, 2, Xq, {
      nNeighbors: 1,
      weights: "uniform",
    });
    expect(pred[0]).toBe(10);
  });

  it("KNN regressor: k=2 uniform mean", () => {
    const Xtrain = [0, 0, 1, 0, 10, 10];
    const y = [0, 10, 100];
    const Xq = [0.4, 0];
    const pred = knnRegressPredict(ex, Xtrain, y, 2, Xq, {
      nNeighbors: 2,
      weights: "uniform",
    });
    close(pred[0]!, 5);
  });

  it("KNN classifier: majority vote and probabilities", () => {
    const Xtrain = [0, 0, 0.1, 0, 1, 1, 1.1, 1];
    const y = [0, 0, 1, 1];
    const Xq = [0.05, 0];
    const r = knnClassifyPredict(ex, Xtrain, y, 2, 2, Xq, {
      nNeighbors: 3,
      weights: "uniform",
    });
    expect(r.pred[0]).toBe(0);
    close(r.probabilities[0]! + r.probabilities[1]!, 1);
  });

  it("KNN classifier tie prefers smaller class id", () => {
    // Two neighbors, different classes, equal distance from midpoint
    const Xtrain = [0, 0, 2, 0];
    const y = [1, 0]; // class 1 at 0, class 0 at 2
    const Xq = [1, 0];
    const r = knnClassifyPredict(ex, Xtrain, y, 2, 2, Xq, {
      nNeighbors: 2,
      weights: "uniform",
    });
    // Equal votes → smallest class id = 0
    expect(r.pred[0]).toBe(0);
    expect(r.tieFlags[0]).toBe(1);
  });

  it("Gaussian NB: separable 1D classes", () => {
    const X = [-2, -1.5, -1, 1, 1.5, 2];
    const y = [0, 0, 0, 1, 1, 1];
    const fit = fitGaussianNb(ex, X, y, 1, 2);
    expect(fit.theta[0]!).toBeLessThan(0);
    expect(fit.theta[1]!).toBeGreaterThan(0);
    close(fit.priors[0]!, 0.5);
    close(fit.priors[1]!, 0.5);
    // Variance smoothed
    expect(fit.variance[0]!).toBeGreaterThan(0);

    const pred = predictGaussianNb(ex, [-1.5, 1.5], fit);
    expect(pred.pred[0]).toBe(0);
    expect(pred.pred[1]).toBe(1);
    expect(accuracy(ex, [0, 1], pred.pred)).toBe(1);
  });

  it("Gaussian NB: user priors override empirical", () => {
    const X = [0, 0, 0, 1, 1];
    const y = [0, 0, 0, 1, 1];
    const fit = fitGaussianNb(ex, X, y, 1, 2, {
      priors: [0.9, 0.1],
    });
    close(fit.priors[0]!, 0.9);
    close(fit.priors[1]!, 0.1);
  });
});
