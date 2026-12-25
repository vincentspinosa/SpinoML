/**
 * Audit 2 model corrections vs scikit-learn (Phase 2 of the engines plan).
 * Each block states the scikit-learn behaviour it pins.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { fitLinearSvd, predictLinear } from "../../../../src/engine/linear-api";
import { fitGaussianNb, predictGaussianNb } from "../../../../src/engine/gnb-api";
import { fitGbmClassifier } from "../../../../src/engine/gbm-api";
import { fitDecisionTree, predictDecisionTree } from "../../../../src/engine/cart-api";
import { fitPca, transformPca } from "../../../../src/engine/pca-api";
import { maxAbsDiff, pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

/** Deterministic LCG in [0, 1). */
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

describe("model corrections vs scikit-learn", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const st = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!st.ok) throw new Error(st.causes.join("; "));
    ex = st.exports;
  });

  it("OLS rank cutoff = eps·max(m,n)·σmax (LinearRegression keeps a nearly collinear column)", () => {
    const r = rng(7);
    const m = 60;
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < m; i++) {
      const a = r() * 4 - 2;
      const b = a + 1e-7 * (r() - 0.5); // σ_min/σ_max ≈ 1e-8: above eps·m, below the old 1e-6·m
      const c = r();
      X.push(a, b, c);
      y.push(1 + 2 * a - 3 * c + 1e6 * (b - a) + 0.01 * (r() - 0.5)); // (b−a) term spans ±0.05
    }
    const ref = pyRef<{ rank: number; pred: number[] }>(
      py("models/audit-models/01.py"),
      { X, y },
    );
    expect(ref.rank).toBe(3);
    const fit = fitLinearSvd(ex, X, y, 3);
    expect(fit.rank).toBe(3);
    const pred = predictLinear(ex, X, fit.coef, fit.intercept);
    // Dropping the small singular value (old 1e-6 cutoff) misses the ±0.05 term;
    // keeping it leaves only round-off at condition number ≈ 1e8.
    expect(maxAbsDiff(pred, ref.pred)).toBeLessThan(1e-3);
    const dropped = fitLinearSvd(ex, X, y, 3, { tol: 1e-6 });
    expect(dropped.rank).toBe(2);
    expect(maxAbsDiff(predictLinear(ex, X, dropped.coef, dropped.intercept), ref.pred)).toBeGreaterThan(1e-2);
  });

  it("GaussianNB epsilon = var_smoothing · max overall feature variance", () => {
    const r = rng(11);
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 80; i++) {
      const c = i % 2;
      y.push(c);
      // Classes 10 apart: overall variance ≈ 25 ≫ within-class variance ≈ 0.08.
      X.push(c * 10 + r(), c * 10 + 0.5 * r());
    }
    const ref = pyRef<{ var: number[]; proba: number[] }>(
      py("models/audit-models/02.py"),
      { X, y },
    );
    const fit = fitGaussianNb(ex, X, y, 2, 2, { varSmoothing: 0.01 });
    expect(maxAbsDiff(fit.variance, ref.var)).toBeLessThan(1e-12);
    const pr = predictGaussianNb(ex, [5, 5, 4, 6, 0.5, 0.2], fit);
    expect(maxAbsDiff(pr.probabilities, ref.proba)).toBeLessThan(1e-9);
  });

  it("GBM multiclass init = log p_k − mean_k log p_k (sklearn _raw_predict_init)", () => {
    const r = rng(3);
    const X: number[] = [];
    const y: number[] = [];
    // Unbalanced classes: 30 / 15 / 5.
    for (let i = 0; i < 50; i++) {
      const c = i < 30 ? 0 : i < 45 ? 1 : 2;
      y.push(c);
      X.push(c + r(), r());
    }
    const ref = pyRef<{ init: number[] }>(
      py("models/audit-models/03.py"),
      { X, y },
    );
    const fit = fitGbmClassifier(ex, X, y, 2, 3, { nEstimators: 1, seed: 0n });
    expect(maxAbsDiff(fit.init, ref.init)).toBeLessThan(1e-12);
  });

  it("CART min_impurity_decrease is weighted by N_t/N (DecisionTreeRegressor)", () => {
    const r = rng(5);
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 120; i++) {
      const x = r() * 10;
      X.push(x);
      y.push(Math.sin(x) + 0.3 * x + 0.1 * (r() - 0.5));
    }
    const Q = Array.from({ length: 50 }, (_, i) => i * 0.2 + 0.05);
    for (const mid of [0.005, 0.02, 0.08]) {
      const ref = pyRef<{ pred: number[]; nodes: number }>(
        py("models/audit-models/04.py"),
        { X, y, Q, mid },
      );
      const fit = fitDecisionTree(ex, X, y, 1, { task: "regressor", minImpurityDecrease: mid, seed: 0n });
      expect(fit.nodeCount).toBe(ref.nodes);
      expect(maxAbsDiff(predictDecisionTree(ex, Q, fit), ref.pred)).toBeLessThan(1e-12);
    }
  });

  it("PCA components and scores carry sklearn's svd_flip signs (tall and wide X)", () => {
    for (const [m, n] of [
      [30, 4],
      [3, 6],
    ] as const) {
      const r = rng(m * 100 + n);
      const X = Array.from({ length: m * n }, (_, i) => r() * 3 - 1.5 + (i % n));
      const ref = pyRef<{ comp: number[]; scores: number[] }>(
        py("models/audit-models/05.py"),
        { X, m, n },
      );
      const k = ref.comp.length / n;
      const fit = fitPca(ex, X, n, { mode: "integer", k });
      expect(maxAbsDiff(fit.components.slice(0, k * n), ref.comp)).toBeLessThan(1e-9);
      expect(maxAbsDiff(transformPca(ex, X, fit, false), ref.scores)).toBeLessThan(1e-9);
    }
  });

  it("SVD keeps relative accuracy of small singular values (one-sided Jacobi, not AᵀA)", () => {
    // Columns with singular values spanning 1 … 1e-10 (condition 1e10): the
    // former Gram-matrix method squared it to 1e20 and lost the small ones.
    const r = rng(17);
    const m = 40;
    const n = 4;
    const X: number[] = [];
    for (let i = 0; i < m; i++) {
      const a = r() - 0.5;
      const b = r() - 0.5;
      X.push(a, a + 1e-5 * b, a + 1e-5 * b + 1e-10 * (r() - 0.5), r() - 0.5);
    }
    const ref = pyRef<{ s: number[] }>(
      py("models/audit-models/06.py"),
      { X },
    );
    expect(ref.s[3]! / ref.s[0]!).toBeLessThan(1e-8);
    const fit = fitPca(ex, X, n, { mode: "all" });
    for (let j = 0; j < n; j++) {
      expect(Math.abs(fit.singularValues[j]! - ref.s[j]!) / ref.s[j]!).toBeLessThan(1e-6);
    }
  });
});
